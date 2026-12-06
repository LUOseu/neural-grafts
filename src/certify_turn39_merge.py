#!/usr/bin/env python3
"""Fixed support-input BF16 merge certificates and exact V0 loader preview."""

import argparse
import gc
import os
from pathlib import Path
import subprocess
from time import perf_counter

from formal_discovery import atomic_json, read_json
from turn39_checkpoint_merge import MANIFEST, PATCH, file_sha256, native_checkpoint_overlay, tensor_sha256, verify_overlay

GPU_UUID = 'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a'
SUPPORT_SHA256 = '733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5'


def guard_gpu(torch, device):
    uuid, used = [part.strip() for part in subprocess.check_output(
        ['nvidia-smi', f'--id={device}', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True).split(',')]
    if (device != 3 or os.environ.get('CUDA_VISIBLE_DEVICES') != '3' or uuid != GPU_UUID or int(used) >= 500
            or torch.cuda.device_count() != 1 or f'GPU-{torch.cuda.get_device_properties(0).uuid}' != GPU_UUID):
        raise ValueError('Expected the idle physically leased BKS GPU3')


def comparison(torch, dynamic, merged):
    if dynamic.shape != merged.shape or not torch.isfinite(dynamic).all() or not torch.isfinite(merged).all():
        raise ValueError('Incomplete or nonfinite paired dynamic/merged logit outputs')
    error = merged - dynamic
    dlp = dynamic.log_softmax(-1)
    mlp = merged.log_softmax(-1)
    kl = (dlp.exp() * (dlp - mlp)).sum(-1)
    return {'logit_rows': len(dynamic), 'vocabulary': dynamic.shape[1],
            'logit_mae': float(error.abs().mean()), 'logit_rmse': float(error.square().mean().sqrt()),
            'logit_max_abs': float(error.abs().max()),
            'kl_dynamic_to_merged_nats_per_row': kl.clamp_min(0.).tolist(),
            'dynamic_argmax': dynamic.argmax(-1).tolist(),'merged_argmax': merged.argmax(-1).tolist(),
            'identical_argmax_rows': int((dynamic.argmax(-1) == merged.argmax(-1)).sum())}


def logits(torch, model, inputs, head):
    with torch.no_grad():
        result = model(**inputs, use_cache=False, output_hidden_states=head is not None)
        rows = torch.arange(len(inputs['input_ids']), device=inputs['input_ids'].device)
        last = inputs['attention_mask'].sum(dim=-1) - 1
        values = result.logits[rows,last].float()
        if head is not None:
            a, b = head
            hidden = result.hidden_states[-1][rows,last].float()
            values = values + ((hidden @ a) @ b)
        return values.cpu()


def scale_adapter(model, factor):
    if factor != 1.:
        for layer in model.modules():
            if hasattr(layer, 'scaling'):
                for name in layer.scaling:
                    layer.scaling[name] *= factor


def fixed_prompts(tok, questions):
    return [tok.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True) for row in questions]


def hf_certify(torch, base, sources, head_path, questions, out):
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = perf_counter()
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.padding_side = 'right'
    prompts = fixed_prompts(tok, questions)
    inputs = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    base_model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16,
                                                     device_map={'':'cuda'}, attn_implementation='sdpa',
                                                     local_files_only=True).eval()
    base_model.requires_grad_(False)
    warm = logits(torch, base_model, inputs, None)
    model_setup_s = perf_counter() - started
    for name, folder in sources.items():
        t = perf_counter()
        meta, _ = verify_overlay(folder)
        if Path(meta['inputs']['base']) != base:
            raise ValueError('Overlay refers to another frozen Qwen model')
        adapter = Path(meta['inputs']['adapter'])
        if (file_sha256(adapter/'adapter_model.safetensors') != meta['inputs']['adapter_tensor_sha256']
                or file_sha256(adapter/'adapter_config.json') != meta['inputs']['adapter_config_sha256']):
            raise ValueError('Dynamic adapter changed after staging')
        dynamic = PeftModel.from_pretrained(base_model, adapter, is_trainable=False,
                                           autocast_adapter_dtype=True).eval()
        scale_adapter(dynamic, meta['inputs']['scale_multiplier'])
        h = None
        if name == 'joint_tail' and head_path is not None:
            payload = torch.load(head_path, weights_only=True, map_location='cpu')
            h = payload['A'].float().cuda(), payload['B'].float().cuda()
            if payload['kind'] != 'rank' or tuple(h[0].shape) != (3584,32) or tuple(h[1].shape) != (32,152064):
                raise ValueError('Expected the exact frozen joint Exit32 affine')
        before = logits(torch, dynamic, inputs, None)
        joint_before = logits(torch, dynamic, inputs, h) if h else None
        base_model = dynamic.unload().eval()
        del dynamic
        preserved = {}
        with torch.no_grad(), safe_open(Path(folder) / PATCH, framework='pt', device='cpu') as patch:
            for key, record in meta['targets'].items():
                param = base_model.get_parameter(key)
                old, chosen = param.detach().cpu(), patch.get_tensor(key)
                if tensor_sha256(old) != record['base_tensor_sha256'] or tensor_sha256(chosen) != record['merged_tensor_sha256']:
                    raise ValueError(f'Merge replay does not match the declared raw parameter {key}')
                preserved[key] = old
                param.copy_(chosen.to(param.device))
        after = logits(torch, base_model, inputs, None)
        joint_after = logits(torch, base_model, inputs, h) if h else None
        cert = {'status': 'COMPLETE', 'scope': 'HF dynamic PEFT vs FP32-merged BF16 stored tensors, identical fixed support inputs; raw T=1 logits',
                'files': {'overlay_manifest_sha256': file_sha256(Path(folder)/MANIFEST),
                          'head_sha256': file_sha256(head_path) if h else None},
                'source_row_ids': [q['source_row_id'] for q in questions],
                'prompt_token_ids': [ids[mask.bool()].tolist() for ids, mask in zip(inputs['input_ids'], inputs['attention_mask'])],
                'dynamic_to_merged': comparison(torch, before, after),
                'dynamic_to_base_reference': comparison(torch, before, warm),
                'joint_dynamic_to_merged_with_identical_exit': comparison(torch, joint_before, joint_after) if h else None,
                'model_setup_s_separate': model_setup_s, 'comparison_allocated_gpu_s': perf_counter() - t}
        with torch.no_grad():
            for key, value in preserved.items():
                param = base_model.get_parameter(key)
                param.copy_(value.to(param.device))
        atomic_json(out / f'{name}.hf_certificate.json', cert)
        print(name, cert['dynamic_to_merged'], flush=True)
        del preserved, h
    del base_model
    del inputs
    gc.collect()
    torch.cuda.empty_cache()


def native_smoke(torch, overlay, questions, out):
    os.environ['VLLM_USE_V1'] = '0'
    from vllm import LLM, SamplingParams
    from vllm.model_executor.model_loader.loader import DefaultModelLoader

    before = DefaultModelLoader._get_weights_iterator
    start = perf_counter()
    directory = Path(overlay)
    with native_checkpoint_overlay(directory):
        pipe = LLM(model=str(directory), dtype='bfloat16', tensor_parallel_size=1,
                   enforce_eager=True, gpu_memory_utilization=.78, max_model_len=2048,
                   max_num_seqs=16, disable_log_stats=True, enable_prefix_caching=False)
    if DefaultModelLoader._get_weights_iterator is not before:
        raise RuntimeError('Thin overlay left a patched loader after native initialization')
    digest_receipts = {}
    proof, _ = verify_overlay(directory)
    internal = pipe.llm_engine.model_executor.driver_worker.model_runner.model
    nh, nk = internal.config.num_attention_heads, internal.config.num_key_value_heads
    dim = internal.config.hidden_size // nh
    left = dim * nh
    width = dim * nk
    for key, details in proof['targets'].items():
        nodes = key.split('.')
        layer = internal.model.layers[int(nodes[2])]
        tensor = layer.self_attn.qkv_proj.weight
        piece = tensor[:left] if nodes[-2] == 'q_proj' else tensor[left + width:left + 2*width]
        checksum = tensor_sha256(piece)
        if checksum != details['merged_tensor_sha256']:
            raise ValueError(f'Native fused qkv loaded wrong bytes for {key}')
        digest_receipts[key] = checksum
    prompts = fixed_prompts(pipe.get_tokenizer(), questions)
    outputs = pipe.generate(prompts, [SamplingParams(temperature=.6, top_p=.95, max_tokens=24, seed=390001+i)
                                      for i in range(len(prompts))], use_tqdm=False)
    payload = {'status':'COMPLETE', 'uuid': GPU_UUID, 'overlay_manifest_sha256':file_sha256(directory / MANIFEST),
               'target_projection_exact_identity':digest_receipts, 'target_count':len(digest_receipts),
               'restored_native_loader': True, 'allocated_gpu_s':perf_counter()-start,
               'support_source_row_ids':[q['source_row_id'] for q in questions],
               'native_seed_smoke_ids':[list(out.outputs[0].token_ids) for out in outputs]}
    atomic_json(out/'vllm_native_smoke.json',payload)
    print('vLLM smoke',len(digest_receipts),'target projection hashes, restored loader',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','support','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--overlay',action='append',default=[])
    parser.add_argument('--joint-head',type=Path)
    parser.add_argument('--native-overlay',type=Path)
    args = parser.parse_args()

    import torch

    guard_gpu(torch,3)
    if file_sha256(args.support) != SUPPORT_SHA256:
        raise ValueError('Merge certification may only touch the original support-only export')
    bank = read_json(args.support)
    if set(bank) != {'support','provenance'}:
        raise ValueError('Expected the standalone support manifest')
    args.out.mkdir(parents=True,exist_ok=True)
    selected = bank['support'][:2]
    sources = {name:Path(folder).resolve(strict=True) for name,folder in (p.split('=',1) for p in args.overlay)}
    if sources:
        hf_certify(torch,args.base.resolve(strict=True),sources,args.joint_head,selected,args.out)
    if args.native_overlay is not None:
        native_smoke(torch,args.native_overlay.resolve(strict=True),selected,args.out)


if __name__ == '__main__':
    main()
