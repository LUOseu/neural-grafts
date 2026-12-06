"""One-card Track 2, authorized by an external SHA-pinned MATH L5 freeze."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from contrastive_runtime import TOP_P
from intervention_runtime import InterventionRuntime, OutputIntervention
from level5_dev_v2 import require_teacher_gate
from level5_rollout import compare_second, run_stage, score_callback
from level5_teachers import load_teacher
from math_pilot import freeze
from official_peft_parity import PEFT_COMMIT, with_official_adapter
from output_control_fit import OutputController

ARMS = ('base','peft12','lora_rank0','lora_rank8','residual_plus','residual_minus','residual_rank0','residual_rank8')
TEMPERATURE = .6
SEED = 991823
CAP = 2048
INGRESS = 16
COUNT = 256
ROOTS = {'lora':'gpu_runs/method_sprint/a6000/level5_dev_v5/lora',
         'residual':'gpu_runs/method_sprint/a6000/level5_dev_v7/residual'}
BASE_CONFIG = '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
GENERATION_CONFIG = '3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f'


def check_release(path, expected_sha, manifest):
    if digest(path) != expected_sha:
        raise ValueError('Sign-off freeze hash mismatch before reading the locked manifest')
    signed = read_json(path)
    if signed['locked_manifest_sha256'] != digest(manifest) or 'track2' not in signed['contracts']:
        raise ValueError('The released locked manifest is absent or different from freeze')
    data = read_json(manifest)
    if set(data) != {'test','provenance'}:
        raise ValueError('Expected an isolated locked test export')
    rows = data['test']
    if (len(rows) != COUNT or len({r['source_row_id'] for r in rows}) != COUNT or
            any(r['level'] != 5 for r in rows)):
        raise ValueError('Expected the exact frozen 256 non-multiple-choice Level 5 panel')
    return signed, data


def verify_artifact(root, prefix, name, signed):
    suffix = f'{prefix}/{name}'
    matches = [value for key,value in signed.items() if key == suffix or key.endswith('/'+suffix)]
    path = root/name
    checksum = digest(path)
    if len(matches) != 1 or matches[0] != checksum:
        raise ValueError(f'Artifact missing from signed freeze or altered: {suffix}')
    return path, checksum


def frozen_artifacts(roots, signed):
    assembled = {'base':{'sha256':'base','action':{}}}
    for role,folder in roots.items():
        def check(name):
            return verify_artifact(folder,ROOTS[role],name,signed)

        teacher_path, sha = check('teacher_frozen.npz')
        driver = read_json(check('driver_contract.json')[0])
        audit = read_json(check('teacher_dense_audit.json')[0])
        fit = read_json(check('teacher_fit.json')[0])
        ladder = read_json(check('ladder/prefix_results.json')[0])
        teacher, meta = load_teacher(teacher_path)
        if (audit['teacher_sha256'] != sha or fit['teacher_sha256'] != sha or driver['locked_test_opened'] or
                ladder['fit_panel'] != 'support' or ladder['calibration_panel'] != 'dev_disjoint_calibration' or
                ladder['audit_panel'] != 'dev_disjoint_audit' or
                ladder['provenance']['selected_teacher_sha256'] != sha or
                any(meta['provenance'][k] != driver[k] or ladder['provenance'][k] != driver[k]
                    for k in ('support_sha256','dev_manifest_sha256'))):
            raise ValueError(f'{role} teacher/controller history is inconsistent')
        require_teacher_gate(audit['fit_gate'],audit['audit_gate'])
        lineage = {'support_sha256':driver['support_sha256'],'dev_manifest_sha256':driver['dev_manifest_sha256']}
        if role == 'lora':
            names = {f'model.layers.{i}.self_attn.v_proj' for i in range(14,26)}
            if set(teacher['lowrank']) != names or any(d.down.shape[0] != 8 or d.scale <= 0
                                                     for d in teacher['lowrank'].values()):
                raise ValueError('Expected exact positive 12-layer rank-8 v_proj teacher')
            assembled['peft12'] = {'sha256':sha,'action':teacher,'lineage':lineage}
        else:
            if set(teacher['steering']) != {14} or driver['teacher'] != 'l14_positive':
                raise ValueError('Expected exact frozen positive l14 residual')
            assembled['residual_plus'] = {'sha256':sha,'action':teacher,'lineage':lineage}
            assembled['residual_minus'] = {'sha256':sha+'/sign=-1',
                'action':{'steering':{14:-teacher['steering'][14]}},'lineage':lineage}
        for rank, name in ((0,'rank0_fitted'),(8,'rank8_conditional')):
            path, factors_sha = check(f'ladder/{name}.npz')
            obj = OutputController.load(path)
            record = ladder['controls'][name]
            calibration = record['calibration']
            if (obj.rank != rank or factors_sha != record['factors_sha256'] or
                    obj.provenance != ladder['provenance'] or calibration['temperature'] != TEMPERATURE or
                    not calibration['matched'] or not record['audit_calibration']['matched']):
                raise ValueError(f'{role}/{name} factors or amplitude do not match the archived equal-weight ladder')
            scale = calibration['scale']
            output = OutputIntervention(obj.mean_shift,obj.left if rank else None,obj.right if rank else None,
                                        obj.mean_hidden if rank else None,scale=scale)
            assembled[f'{role}_rank{rank}'] = {'sha256':f'{factors_sha}/{scale:.17g}',
                'action':{'output_control':output},'scale':scale,'lineage':lineage}
    return {key:assembled[key] for key in ARMS}


def verify_peft(source, manifest):
    import peft
    import torch
    import transformers

    stamp = read_json(manifest)
    if (stamp['commit'] != PEFT_COMMIT or peft.__version__ != '0.15.2' or
            not Path(peft.__file__).resolve().is_relative_to(source.resolve())):
        raise ValueError('Expected the pinned official PEFT package checkout')
    for name, checksum in stamp['sha256'].items():
        if digest(source/name) != checksum:
            raise ValueError(f'PEFT source hash changed: {name}')
    return torch, {'peft_commit':PEFT_COMMIT,'peft_version':peft.__version__,
                   'torch':str(torch.__version__),'transformers':transformers.__version__}


def run(args):
    signed,panel = check_release(args.freeze,args.expected_freeze_sha256,args.manifest)
    arms = frozen_artifacts({role:args.artifacts/role for role in ROOTS},signed['artifact_sha256'])
    settings = signed['contracts']['track2']
    expected = {'shared_slots':4,'suffix_slots':4,'per_ticket_cap':CAP,'suffix_pool_tokens':4096,
        'top_p':TOP_P,'temperature':TEMPERATURE,'ingress':INGRESS,'seed':SEED,'shared_stream':660,
        'suffix_stream':661,'arms':list(arms),'scales':{name:arm['scale'] for name,arm in arms.items() if 'scale' in arm}}
    if any(settings[key] != value for key,value in expected.items()):
        raise ValueError('Runtime, arms, or amplitudes differ from the signed Track 2 freeze')
    if (digest(args.model/'config.json') != BASE_CONFIG or digest(args.model/'generation_config.json') != GENERATION_CONFIG):
        raise ValueError('Checkpoint configuration differs from the frozen dev release')
    torch, versions = verify_peft(args.peft_source,args.peft_receipt)
    manifest_sha = signed['locked_manifest_sha256']
    model = str(args.model)
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    identity = {'runtime':'BF16 Transformers SDPA; official PEFT unmerged only in peft12',
                'freeze_sha256':args.expected_freeze_sha256,'locked_manifest_sha256':manifest_sha,
                'track2_freeze':signed['contracts']['track2'],'model_config_sha256':BASE_CONFIG,
                'generation_config_sha256':GENERATION_CONFIG,'arm_sha256':{name:a['sha256'] for name,a in arms.items()},
                'code_sha256':digest(Path(__file__)),'seed':SEED,'streams':[660,661],'temperature':TEMPERATURE,
                'ingress':INGRESS,'per_ticket_cap':CAP,'suffix_pooled_cap':4096,'slots':4}|versions
    if args.preflight:
        freeze(out/'preflight.json',{'status':'READY'}|identity)
        return
    gpu = os.environ.get('THRIFT_LOCKED_GPU_UUID')
    if gpu != settings['physical_gpu_uuid'] or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu or torch.cuda.device_count() != 1:
        raise ValueError('Expected exactly one leased BKS UUID and CUDA device')
    questions = panel['test']
    identity |= {'gpu_uuid':gpu,'gpu_name':torch.cuda.get_device_name(0)}
    freeze(out/'contract.json',identity)
    entry_start = perf_counter()
    config = {'model':model,'official_checkout':str(args.checkout),'task':'math_pilot','seed':SEED,'max_tokens':CAP}
    runtime = InterventionRuntime(config,{'support':[],'dev':[],'test':questions},layers=(14,),
                                  messages=lambda q:q['messages'],score=score_callback)
    base_model_load_s = perf_counter()-entry_start
    start = perf_counter()
    wrapped,layers = with_official_adapter(runtime.model,arms['peft12']['action']['lowrank'])
    if wrapped.get_base_model() is not runtime.model or any(layer['merged'] for layer in layers.values()):
        raise ValueError('PEFT runtime must retain the same unmerged base model')
    torch.cuda.synchronize()
    adapter_install_s = perf_counter()-start
    common = {'manifest_sha256':manifest_sha,'frozen_test_manifest_sha256':manifest_sha,'cap':CAP,
              'slots':4,'ingress':INGRESS,'temperature':TEMPERATURE,'runtime_provenance':identity}
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'shared_base4'})
    with wrapped.disable_adapter():
        shared = run_stage(runtime,'test',questions,out/'shared',stage='shared',action_sha256='base',**common)
    if args.phase == 'first':
        atomic_json(out/'first_stage.json',{'status':'COMPLETE','summary_sha256':shared['summary_sha256'],
            'questions':COUNT,'generated_tokens':shared['generated_tokens'],'generation_wall_s':shared['generation_wall_s'],
            'model_load_s':base_model_load_s,'adapter_install_s':adapter_install_s})
        return
    from level5_locked_track2_prefix import measure_locked_prefixes
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'fixed_prefix_diagnostic'})
    measure_locked_prefixes(runtime,wrapped,shared,arms,out)
    outcomes = {}
    for name,arm in arms.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'suffix','arm':name})
        with (nullcontext() if name=='peft12' else wrapped.disable_adapter()):
            outcomes[name] = run_stage(runtime,'test',questions,out/'suffix'/name,stage='second',budget=4096,
                action={} if name=='peft12' else arm['action'],action_sha256=arm['sha256'],**common)
        baseline = outcomes['base']
        measurement = compare_second(shared,baseline,outcomes[name])
        atomic_json(out/'contrasts'/f'{name}.json',measurement)
    atomic_json(out/'summary.json',{'status':'COMPLETE','first_stage_sha256':shared['summary_sha256'],
        'contract_sha256':digest(out/'contract.json'),'timing_scope':'BKS RTX3090 online generation only; shared Base4 plus arm suffix',
        'shared_generation_gpu_h':shared['generation_wall_s']/3600,'setup_s':base_model_load_s,
        'adapter_install_s':adapter_install_s,'prefix_diagnostic_sha256':digest(out/'fixed_prefix.json'),
        'arms':{name:{'summary_sha256':r['summary_sha256'],'suffix_gpu_h':r['generation_wall_s']/3600,
             'online_gpu_h':(shared['generation_wall_s']+r['generation_wall_s'])/3600,
             'online_generated_tokens':shared['generated_tokens']+r['generated_tokens'],
             'paired_sha256':digest(out/'contrasts'/f'{name}.json')} for name,r in outcomes.items()}})
    atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'suffix'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('freeze','manifest','artifacts','model','checkout','peft-source','peft-receipt','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expected-freeze-sha256',required=True)
    p.add_argument('--phase',choices=('first','all'),default='all')
    p.add_argument('--preflight',action='store_true')
    run(p.parse_args())


if __name__=='__main__':
    main()
