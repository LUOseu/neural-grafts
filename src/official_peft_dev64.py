#!/usr/bin/env python3
"""Same-BKS-device PEFT-disabled vs official PEFT enabled L5 development suffix."""

import argparse
import fcntl
import os
from pathlib import Path
import time

from formal_discovery import atomic_json, digest, read_json
from level5_dev import TEMPERATURE, dev_manifest, runtime
from level5_dev_v2 import require_teacher_gate
from level5_rollout import compare_second, run_stage
from level5_teachers import load_teacher
from math_pilot import freeze
from official_peft_parity import PEFT_COMMIT, with_official_adapter

EXPECTED_BASE='7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'


def shared_stage(path,dev,manifest_sha):
    summary=read_json(path/'summary.json')
    if (summary['status']!='COMPLETE' or summary['manifest_sha256']!=manifest_sha or summary['panel']!='dev'
            or summary['stage']!='shared' or summary['source_row_ids']!=[row['source_row_id'] for row in dev]
            or summary['seed']!=991823 or summary['slots']!=4 or summary['per_ticket_cap']!=2048
            or summary['contract_sha256']!=digest(path/'contract.json')):
        raise ValueError('Shared archive does not match the frozen full64 Base stage')
    questions=[[] for _ in dev]
    for name,checksum in sorted(summary['receipt_sha256'].items()):
        receipt=path/'receipts'/name
        if digest(receipt)!=checksum:
            raise ValueError(f'Shared archive receipt changed: {name}')
        for row in read_json(receipt)['rows']:
            questions[row['q']].append(row)
    for rows in questions:
        rows.sort(key=lambda row:row['member'])
        if [row['member'] for row in rows]!=list(range(4)):
            raise ValueError('Shared archive does not cover every question and first-stage slot')
    if (sum(len(row) for row in questions)!=summary['offers'] or
            sum(row['tokens'] for bank in questions for row in bank)!=summary['generated_tokens']):
        raise ValueError('Shared archive token/ballot ledger fails')
    return summary|{'questions':questions,'summary_sha256':digest(path/'summary.json')}


def preflight(args):
    import peft
    import torch
    import transformers

    source=read_json(args.source_receipt)
    if (source['commit']!=PEFT_COMMIT or peft.__version__!='0.15.2'
            or not Path(peft.__file__).is_relative_to(args.source_root.resolve())):
        raise ValueError('PEFT import does not resolve to pinned official source')
    for name,checksum in source['sha256'].items():
        if digest(args.source_root/name)!=checksum:
            raise ValueError(f'Official PEFT source changed: {name}')
    dev=dev_manifest(args.dev_manifest)['dev']
    dev_sha=digest(args.dev_manifest)
    audit=read_json(args.teacher_audit)
    require_teacher_gate(audit['fit_gate'],audit['audit_gate'])
    teacher_sha=digest(args.teacher)
    if audit['teacher_sha256']!=teacher_sha or digest(args.model/'config.json')!=EXPECTED_BASE:
        raise ValueError('PEFT baseline teacher or model differs from the archived frozen L1')
    action,metadata=load_teacher(args.teacher)
    expected={f'model.layers.{i}.self_attn.v_proj' for i in range(14,26)}
    if (metadata['provenance']['dev_manifest_sha256']!=dev_sha
            or set(action.get('lowrank',{}))!=expected
            or any(d.down.shape[0]!=8 or d.scale<=0 for d in action['lowrank'].values())):
        raise ValueError('Teacher factors differ from the frozen 12-layer rank-8 L1')
    shared=shared_stage(args.shared,dev,dev_sha)
    frozen={'scope':'frozen64_dev_same_BKS_device_paired_suffix_only',
       'teacher_sha256':teacher_sha,'teacher_audit_sha256':digest(args.teacher_audit),
       'shared_summary_sha256':shared['summary_sha256'],'dev_manifest_sha256':dev_sha,
       'model_config_sha256':digest(args.model/'config.json'),
       'model_generation_config_sha256':digest(args.model/'generation_config.json'),
       'source_receipt_sha256':digest(args.source_receipt),'peft_version':peft.__version__,
       'peft_commit':PEFT_COMMIT,'torch':str(torch.__version__),'transformers':transformers.__version__,
       'runner_sha256':digest(Path(__file__)),'locked_test_opened':False}
    return dev,shared,action,frozen


def run(args):
    dev,shared,action,contract=preflight(args)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.preflight:
        freeze(args.out/'dispatch_preflight.json',{'status':'READY'}|contract)
        return
    import torch
    with (args.out/'worker.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=os.environ.get('THRIFT_LOCKED_GPU_UUID')
        if not gpu or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu or torch.cuda.device_count()!=1:
            raise ValueError('Expected one physical leased GPU in CUDA_VISIBLE_DEVICES')
        freeze(args.out/'contract.json',contract|{'device_uuid':gpu})
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'model_and_peft_load'})
        start=time.perf_counter()
        engine=runtime(args,dev,[])
        model_load_s=time.perf_counter()-start
        start=time.perf_counter()
        wrapped,layers=with_official_adapter(engine.model,action['lowrank'])
        engine.model=wrapped
        torch.cuda.synchronize()
        adapter_install_s=time.perf_counter()-start
        provenance={'engine':'paired HF + official unmerged PEFT', 'device_name':torch.cuda.get_device_name(0),
            'device_uuid':gpu,'peft_version':contract['peft_version'],'peft_commit':PEFT_COMMIT,
            'teacher_sha256':contract['teacher_sha256']}
        common={'stage':'second','manifest_sha256':contract['dev_manifest_sha256'],'temperature':TEMPERATURE,
                'runtime_provenance':provenance}
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'peft_disabled_base'})
        with wrapped.disable_adapter():
            base=run_stage(engine,'dev',dev,args.out/'base',action_sha256='official_peft_disabled',**common)
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'peft_enabled'})
        peft=run_stage(engine,'dev',dev,args.out/'peft',action_sha256=contract['teacher_sha256'],**common)
        comparison=compare_second(shared,base,peft)
        out={'status':'COMPLETE','provenance':provenance,'contract_sha256':digest(args.out/'contract.json'),
             'scope':'BKS same-GPU suffix score pair, combined with immutable common A6000 first bank',
             'question_count':64,'model_setup_s':model_load_s,'adapter_install_s':adapter_install_s,
             'timing_scope':'Both reported suffix schedules measured independently on the same BKS card. '
                'Archive first-stage tokens are included in quality and excluded from BKS timing.',
             'layers':layers,'comparison':comparison,
             'base_suffix_generation_gpu_h':base['generation_wall_s']/3600.,
             'peft_suffix_generation_gpu_h':peft['generation_wall_s']/3600.}
        atomic_json(args.out/'summary.json',out)
        atomic_json(args.out/'progress.json',{'status':'COMPLETE','stage':'peft_enabled'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','checkout','dev-manifest','teacher','teacher-audit','shared','source-root','source-receipt','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    run(parser.parse_args())


if __name__=='__main__':
    main()
