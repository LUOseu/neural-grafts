#!/usr/bin/env python3
"""Separately charge frozen native K20 confidence readers and exact archived-bank voting."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from blackbox_factorial import paired
from contrastive_runtime import boxed_open_step, decode
from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import (K_VALUES, MODEL_CONFIG_SHA256, UUID, freeze_record, locked_questions,
                                  replay_bank, require_bks_gpu1, verified_arm_bank, verify_frozen_paths)
from math_pilot_audit import confidence_auc
from official_cisc_archive import boxed_span, compare_question


NATIVE_CISC_SOURCE={
    'confidence':'f190f4737bc68d02d8dc41d37a76e4a72379145968568a317cb94fe98960b565',
    'runner':'ddc2ee99f5466ab2d73a5a9b8fb9c215e8644481ec30e010e1b3fe76d1608be3',
    'aggregator':'ef478efd5a78eef4c399c77bc1610dee3a56be618f451252f597f737531a17c4',
}
SUPPORT_RECEIPTS='gpu_runs/method_sprint/a6000/math_l5_support/'


def load_support_calibration(path,protocol,freeze_hash):
    value=read_json(path)
    pinned=protocol['artifact_sha256']
    if (value['archive_summary_sha256']!=pinned[SUPPORT_RECEIPTS+'summary.json']
            or value['archive_contract_sha256']!=pinned[SUPPORT_RECEIPTS+'contract.json']
            or value['freeze_sha256']!=freeze_hash or value['count']!=960 or not 0<value['finite']<=960
            or any(value[k]!=v for k,v in {'beta':.25,'score_clip':2.,'scale':1000,'missing':'neutral'}.items())
            or not np.isfinite([value['support_mean'],value['support_std']]).all() or value['support_std']<=0):
        raise ValueError('Expected signed support-only confidence calibration')
    return value


def cross_batch_audit(native,bank,k_values=K_VALUES):
    audits={}
    for k in k_values[:-1]:
        own=verified_arm_bank(native,k)
        tokens=[(row['q'],row['slot']) for left,right in zip(own,bank) for row,ref in zip(left,right)
                if row['token_ids']!=ref['token_ids'] or row['seed']!=ref['seed']]
        answers=[(row['q'],row['slot']) for left,right in zip(own,bank) for row,ref in zip(left,right)
                if row['answer']!=ref['answer']]
        audits[f'k{k}']={'token_or_seed_mismatch_tickets':len(tokens),'normalized_answer_mismatch_tickets':len(answers),
                         'audited_tickets':len(bank)*k,'token_or_seed_mismatch_coordinates':tokens,
                         'normalized_answer_mismatch_coordinates':answers}
    return audits


def score_exact_ids(prompt_ids,rows,model,tokenizer,torch):
    copies=[row['token_ids'] for row in rows]
    if any(not tokens for tokens in copies):
        raise ValueError('A native ticket lacks generated token IDs')
    sequences=[prompt_ids[row['q']]+tokens[:-1] for row,tokens in zip(rows,copies)]
    width=max(map(len,sequences))
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids=torch.full((len(rows),width),pad,device='cuda',dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,sequence in enumerate(sequences):
        ids[i,:len(sequence)]=torch.tensor(sequence,device='cuda')
        mask[i,:len(sequence)]=1
    head=model.get_output_embeddings()
    scores=[]
    with torch.inference_mode():
        hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        for i,(row,tokens) in enumerate(zip(rows,copies)):
            start=len(prompt_ids[row['q']])-1
            values=[]
            for lo in range(0,len(tokens),128):
                target=torch.tensor(tokens[lo:lo+128],device='cuda').unsqueeze(-1)
                logits=head(hidden[i,start+lo:start+lo+len(target)]).float()
                normalizer=logits.logsumexp(dim=-1)
                certainty=normalizer-logits.mean(dim=-1)-np.log(logits.shape[-1])
                likelihood=logits.gather(1,target).squeeze(1)-normalizer
                values.append(torch.stack((certainty,likelihood)).cpu().numpy())
            values=np.concatenate(values,axis=1)
            if values.shape!=(2,len(tokens)) or not np.isfinite(values).all():
                raise ValueError('Invalid full-vocab teacher-forced score')
            text=decode(tokenizer,tokens)
            onset=boxed_open_step(tokenizer,tokens,text)
            pre=values[:,:onset].mean(axis=1) if onset else (None,None)
            scores.append({'q':row['q'],'slot':row['slot'],'tokens':len(tokens),'pre_boxed_step':onset,
                           'pre_boxed_self_certainty':float(pre[0]) if pre[0] is not None else None,
                           'pre_boxed_mean_logprob':float(pre[1]) if pre[1] is not None else None,
                           'full_self_certainty':float(values[0].mean()),'full_mean_logprob':float(values[1].mean()),
                           'decoded_text_exact_match':text==row['text']})
    return scores


def source_record(args,native):
    return {'native_summary_sha256':digest(args.native/'summary.json'),
            'native_k20_summary_sha256':native['arm_summary_sha256']['20'],'manifest_sha256':digest(args.manifest),
            'protocol_sha256':args.expected_freeze_sha256,'physical_gpu_uuid':UUID,
            'reader_source_sha256':digest(Path(__file__)),'answer_regeneration':False}


def reader_cost(native,setup,wall):
    k20=native['arms']['20']['measured_gpu_resident_h']
    return {'reader_wall_s':wall,'one_card_reader_gpu_h':wall/3600.,'model_load_wall_s':setup,
            'reader_plus_load_gpu_h':(setup+wall)/3600. if setup is not None else None,'native_k20_gpu_resident_h':k20,
            'native_k20_plus_reader_gpu_resident_h':k20+wall/3600.,
            'native_k20_plus_cold_reader_gpu_resident_h':k20+(setup+wall)/3600. if setup is not None else None}


def certainty_diagnostic(rows,bank):
    qids=np.asarray([row['q'] for row in rows])
    correct=np.asarray([bank[row['q']][row['slot']]['correct'] for row in rows],dtype=bool)
    values={field:np.asarray([row[field] for row in rows],dtype=float) for field in
            ('pre_boxed_self_certainty','pre_boxed_mean_logprob','full_self_certainty','full_mean_logprob')}
    values['negative_length']=-np.asarray([row['tokens'] for row in rows],dtype=float)
    common=np.logical_and.reduce([np.isfinite(score) for score in values.values()])
    return {'scope':'question-macro AUROC on exactly the same resolved mixed tickets for each feature, no fitting',
            'eligible_tickets':int(common.sum()),'results':{field:confidence_auc(score,qids,correct,common)
            for field,score in values.items()}}


def run_certainty(args,protocol,native,bank,questions,*,calibration_loader=load_support_calibration,k_values=K_VALUES):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    calibration_loader(args.calibration,protocol,args.expected_freeze_sha256)
    metadata=source_record(args,native)|{'reader':'BF16 HF SDPA, untempered full-vocabulary teacher-forcing on native token IDs',
                                        'calibration_sha256':digest(args.calibration)}
    freeze_record(args.out/'contract.json',metadata)
    path=args.native/'native_prompt_ids.json'
    tokens=read_json(path)
    if digest(path)!=native['native_prompt_ids_sha256'] or tokens['question_ids']!=[row['source_row_id'] for row in questions]:
        raise ValueError('Frozen vLLM prompt IDs do not align with the question export')
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
                                               attn_implementation='sdpa',local_files_only=True).eval()
    model.requires_grad_(False)
    setup=perf_counter()-start
    atomic_json(args.out/'setup_cost.json',{'model_load_wall_s':setup})
    prompt_ids=tokens['prompt_ids']
    for q,group in enumerate(bank):
        receipt=args.out/'receipts'/f'{q:04}.json'
        if not receipt.exists():
            start=perf_counter()
            candidates=sorted(group,key=lambda row:row['tokens'])
            scores=[]
            for begin in range(0,len(group),4):
                scores.extend(score_exact_ids(prompt_ids,candidates[begin:begin+4],model,tokenizer,torch))
            scores.sort(key=lambda row:row['slot'])
            atomic_json(receipt,{'question_id':questions[q]['source_row_id'],'rows':scores,'reader_wall_s':perf_counter()-start})
        atomic_json(args.out/'progress.json',{'status':'RUNNING','reader':'full-vocab certainty','questions_done':q+1})
    finalize_certainty(args,protocol,native,bank,questions,calibration_loader=calibration_loader,k_values=k_values)


def finalize_certainty(args,protocol,native,bank,questions,*,calibration_loader=load_support_calibration,k_values=K_VALUES):
    cal=calibration_loader(args.calibration,protocol,args.expected_freeze_sha256)
    metadata=read_json(args.out/'contract.json')
    expected=source_record(args,native)|{'calibration_sha256':digest(args.calibration)}
    expected.pop('reader_source_sha256')  # The frozen device reader keeps its original source hash.
    if any(metadata.get(key)!=value for key,value in expected.items()):
        raise ValueError('Frozen confidence receipt provenance differs from the authorized native bank')
    setup_path=args.out/'setup_cost.json'
    setup=read_json(setup_path)['model_load_wall_s'] if setup_path.is_file() else None
    costs=0.
    rows=[]
    hashes={}
    for q,group in enumerate(bank):
        receipt=args.out/'receipts'/f'{q:04}.json'
        record=read_json(receipt)
        if (record['question_id']!=questions[q]['source_row_id'] or [(row['q'],row['slot'],row['tokens']) for row in record['rows']]
                !=[(row['q'],row['slot'],row['tokens']) for row in group]):
            raise ValueError('Confidence receipt is not aligned to the K20 bank')
        rows.extend(record['rows'])
        costs+=record['reader_wall_s']
        hashes[receipt.name]=digest(receipt)
    start=perf_counter()
    replay=replay_bank(bank,[(row['q'],row['slot'],row['pre_boxed_self_certainty']) for row in rows],cal,k_values)
    for data in replay.values():
        data['paired_certainty_vs_uniform']=paired(data['normalized_certainty']['winner_correct'],
                                                  data['normalized_uniform']['winner_correct'])
    replay_wall=perf_counter()-start
    atomic_json(args.out/'summary.json',metadata|{'status':'COMPLETE','confidence_receipt_sha256':hashes,
        'cpu_finalizer_sha256':digest(Path(__file__)),
        'neutral_replay_source_sha256':digest(Path(__file__).with_name('level5_locked_native.py')),
        'reader_cost':reader_cost(native,setup,costs)|{'cpu_replay_wall_s':replay_wall,
                       'replay_has_no_measured_online_gpu_savings':True},
        'pre_boxed_missing':sum(row['pre_boxed_self_certainty'] is None for row in rows),
        'native_text_decode_exact_mismatch':sum(not row['decoded_text_exact_match'] for row in rows),
        'readout_curve':replay,'feature_diagnostic':certainty_diagnostic(rows,bank),
        'cross_batch_native_vs_k20_prefix':cross_batch_audit(args.native,bank,k_values)})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','reader':'full-vocab certainty','questions_done':len(bank)})


class BufferedCISC:
    """Batch the upstream author's likelihood API while preserving their exact confidence prompt."""
    def __init__(self,author):
        self.author=author
        self.tokenizer=author.tokenizer
        self.pending=[]
        self.cache={}

    def get_completion_likelihoods(self,prefixes,completions,enable_formatting):
        if list(completions)!=['0','1'] or enable_formatting:
            raise ValueError('Expected the frozen official binary CISC mode')
        values=[]
        for prompt in prefixes:
            if prompt not in self.cache:
                self.pending.append(prompt)
            values.append(self.cache.get(prompt))
        return values

    def pay(self):
        selected=list(dict.fromkeys(self.pending))
        for i in range(0,len(selected),4):
            prompts=selected[i:i+4]
            scores=self.author.get_completion_likelihoods(prompts,['0','1'],enable_formatting=False)
            if len(scores)!=len(prompts):
                raise ValueError('Official CISC runner changed candidate count')
            self.cache.update(zip(prompts,scores))
        self.pending=[]
        return len(selected)


def run_cisc(args,native,bank,questions):
    import torch
    sys.path.insert(0,str(args.cisc_modules))
    from cisc.src import confidence_extraction as conf
    from cisc.src.datasets import math as author_math, math_util
    from cisc.src.post_processing import aggregators
    from cisc.src.post_processing.util import softmax
    from cisc.src.runners import hugging_face_runner

    files={'confidence':conf,'runner':hugging_face_runner,'aggregator':aggregators}
    if {k:digest(Path(module.__file__)) for k,module in files.items()}!=NATIVE_CISC_SOURCE:
        raise ValueError('Official CISC implementation differs from completed 64-dev check')
    banksha=native['arm_summary_sha256']['20']
    metadata=source_record(args,native)|{'reader':'official binary CISC, softmax .2',
        'official_commit':'40011d9745662612ec125683eae47a1e6572b0bb','official_source_sha256':NATIVE_CISC_SOURCE,
        'source_k20_summary_sha256':banksha,'batch_size_upstream_likelihood_api':4}
    freeze_record(args.out/'contract.json',metadata)
    kind=conf.ConfidenceExtractionType
    config=conf.AggregatedConfidenceExtractionConfig(kind.NONE,kind.BINARY.value,False)
    start=perf_counter()
    runner=hugging_face_runner.Runner(str(args.model),torch_dtype=torch.bfloat16)
    setup=perf_counter()-start
    results=[]
    costs=0.
    hashes={}
    for i,(question,candidates) in enumerate(zip(questions,bank)):
        receipt=args.out/'receipts'/f'{i:04}.json'
        if not receipt.exists():
            start=perf_counter()
            buffered=BufferedCISC(runner)
            rows=[row|{'normalized_key':row['answer'],'normalized_correct':row['correct']} for row in candidates]
            chat=runner.tokenizer.apply_chat_template(question['messages'],add_generation_prompt=True,tokenize=False)
            for row in rows:
                conf.generate_confidence(chat,row['text'],boxed_span(row['text'],math_util),buffered,config,None)
            confidence_calls=buffered.pay()
            result=compare_question(question,rows,buffered,conf,aggregators,author_math,math_util,config,softmax)
            if buffered.pending:
                raise ValueError('A CISC confidence prompt changed between construction and scoring')
            atomic_json(receipt,{'result':result,'reader_wall_s':perf_counter()-start,'confidence_unique_prompts':confidence_calls})
        record=read_json(receipt)
        if record['result']['source_row_id']!=question['source_row_id'] or len(record['result']['ballots'])!=len(candidates):
            raise ValueError('Official CISC receipt is not aligned to the K20 bank')
        costs+=record['reader_wall_s']
        results.append(record['result'])
        hashes[receipt.name]=digest(receipt)
        atomic_json(args.out/'progress.json',{'status':'RUNNING','reader':'official CISC','questions_done':i+1})
    total={mode:{m:sum(row[mode][m] for row in results) for m in ('uniform_correct','cisc_correct')}
           for mode in ('native','normalized')}
    comparisons={mode:paired([row[mode]['cisc_correct'] for row in results],[row[mode]['uniform_correct'] for row in results])
                 for mode in ('native','normalized')}
    atomic_json(args.out/'summary.json',metadata|{'status':'COMPLETE','results':results,'totals':total,
        'paired_cisc_vs_author_majority':comparisons,'receipt_sha256':hashes,'cost':reader_cost(native,setup,costs),
        'confidence_missing':dict(Counter('missing' if row['p_true'] is None else 'present' for q in results for row in q['ballots']))})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','reader':'official CISC','questions_done':len(bank)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','manifest','out','freeze','native'):
        parser.add_argument(f'--{key}',required=True,type=Path)
    parser.add_argument('--expected-freeze-sha256',required=True)
    arm=parser.add_mutually_exclusive_group(required=True)
    arm.add_argument('--calibration',type=Path)
    arm.add_argument('--cisc-modules',type=Path)
    parser.add_argument('--finalize-only',action='store_true',help='Finalize already complete confidence receipts on CPU')
    args=parser.parse_args()
    protocol=verify_frozen_paths(args.freeze,args.expected_freeze_sha256,args.manifest)
    if args.finalize_only:
        if not args.calibration:
            raise ValueError('CPU finalization requires frozen confidence calibration')
    else:
        if digest(args.model/'config.json')!=MODEL_CONFIG_SHA256:
            raise ValueError('Expected frozen Qwen model configuration')
        require_bks_gpu1()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        questions=locked_questions(args.manifest)
        native=read_json(args.native/'summary.json')
        native_contract=read_json(args.native/'contract.json')
        if (native['status']!='COMPLETE' or native_contract['manifest_sha256']!=digest(args.manifest)
                or native_contract['physical_gpu_uuid']!=UUID or native_contract['freeze_sha256']!=args.expected_freeze_sha256):
            raise ValueError('Selected K20 archive differs from the authorized run')
        if (args.out/'summary.json').is_file():
            current=read_json(args.out/'summary.json')
            if current['status']!='COMPLETE' or current['native_summary_sha256']!=digest(args.native/'summary.json'):
                raise ValueError('Completed readout points to a different native run')
            return
        bank=verified_arm_bank(args.native,20)
        if args.finalize_only:
            finalize_certainty(args,protocol,native,bank,questions)
        elif args.cisc_modules:
            run_cisc(args,native,bank,questions)
        else:
            run_certainty(args,protocol,native,bank,questions)


if __name__=='__main__':
    main()
