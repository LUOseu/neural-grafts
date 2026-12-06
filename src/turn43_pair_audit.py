#!/usr/bin/env python3
"""Write Turn43 new-arm same-card Dev64 pairs with exact paired inference."""

import argparse
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json
from turn38_zero_preempt_eval import UUIDS
from turn39_math_audit import cluster_seeds
from turn40_data import load_panel
from turn40_math_audit import validation_receipt
from turn42_eval_audit import DEV_SHAS, bound_checkpoint, countdown_panel, render_panel
from turn43_countdown_eval import register_last8
from turn43_fit_audit import PLANS
from turn43_math_eval import NEW_PROFILE, PRIMARY, SECOND, SEEDS, cells
from turn43_probe_audit import compare


def report(run, task, arm, dev_path):
    gpu,_ = PLANS[task,arm]
    dev = load_panel(dev_path,DEV_SHAS[task],task,'dev')
    fit,merge = bound_checkpoint(run,arm)
    fits = {arm:{'fit':fit,'merge':merge}}
    directory=run/'eval'/f'gpu{gpu}'
    if merge['train_gpu_uuid']!=UUIDS[gpu]:
        raise ValueError('Target was assigned a different physical evaluation GPU from its training lane')
    if task=='countdown':
        register_last8()
        bank,effects=countdown_panel(run,directory,(arm,),fits,gpu,dev)
    else:
        bank={a:validation_receipt(directory/a,NEW_PROFILE,a,cells) for a in ('base',arm)}
        treat,ref=bank[arm],bank['base']
        if (treat['device']!=ref['device'] or ref['device']['gpu_uuid']!=UUIDS[gpu]
                or treat['overlay_manifest_sha256']!=merge['overlay_manifest_sha256']
                or ref['overlay_manifest_sha256'] is not None):
            raise ValueError('MATH pair is not bound to the correct single card and terminal checkpoint')
        left,right = treat['metrics'],ref['metrics']
        cross=[(left[f'seed_{s}/sample_k8'],right[f'seed_{s}/sample_k12']) for s in SEEDS]
        greedy=f'seed_{PRIMARY}/greedy_k1'
        effects={arm:compare(left,right,SEEDS) | compare(left,right,(PRIMARY,SECOND),modes=(4,)) | {
            'greedy_k1':paired(left[greedy]['correctness'],right[greedy]['correctness']) | {'seed':PRIMARY},
            'sample_k8_vs_same_seed_base_k12':{
                'question_clustered_all_seeds':cluster_seeds([a['correctness'] for a,_ in cross],
                                                              [b['correctness'] for _,b in cross]),
                'by_seed':{str(seed):paired(a['correctness'],b['correctness']) | {
                    'same_card_inference_wall_saving':1-a['wall_s']/b['wall_s']}
                    for seed,(a,b) in zip(SEEDS,cross)}}}}
    return {'status':'COMPLETE','task':task,'gpu':gpu,'gpu_uuid':UUIDS[gpu],'test_used':False,
            'fits':fits,'arms':bank,'paired_vs_base':effects,'dev_sha256':DEV_SHAS[task]}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--dev',type=Path,required=True)
    parser.add_argument('--task',choices=('math','countdown'),required=True)
    parser.add_argument('--arm',choices=('last8','last14'),required=True)
    args=parser.parse_args()
    result=report(args.run,args.task,args.arm,args.dev)
    out=args.run/'pairs'/f"gpu{result['gpu']}"/args.arm
    atomic_json(out/'audited_summary.json',result)
    markdown=out/'RESULT.tmp'
    markdown.write_text(render_panel(result).replace('# Turn42 ', '# Turn43 ', 1))
    markdown.replace(out/'RESULT.md')
