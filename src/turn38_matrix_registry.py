#!/usr/bin/env python3
"""Create a sealed dev dispatch registry from support-only fit artifacts."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json,digest,read_json


def exit_entry(root,name):
    folder=root/name
    p=folder/'summary.json'
    r=read_json(p)
    guard=read_json(folder/'support_guard.json')
    kl=float(r['exported_checkpoint_forward_kl'])
    ck=folder/'checkpoints'/'exit_ln_dpo.pt'
    tracked=r['checkpoint']
    if isinstance(tracked,dict):
        expected=tracked.get('sha256')
    else:
        expected=None
    if expected and expected!=digest(ck):
        raise ValueError('Exit checkpoint changed')
    if r['status']!='COMPLETE' or r['untrained_fallback'] or guard['passed'] is not True or not 0<=kl<=.05:
        return None,{'reason':'support_gate','fitted_KL':kl,'guard_passed':guard['passed']}
    return {'exit':str(ck),'fit_summary':str(p),'exit_sha256':digest(ck)}, {
        'fitted_KL':kl,'summary_sha256':digest(p),'guard_sha256':digest(folder/'support_guard.json')}


def depth_entry(root,name,joint):
    p=root/'turn38_depth_fit'/name/'postrefit_scale'/'summary.json'
    r=read_json(p)
    if r['status'] not in ('COMPLETE','ORIGINAL_IN_TARGET'):
        return None,{'reason':r['status']}
    kl=float(r['selected_kl'])
    if not 0<=kl<=.05:
        return None,{'reason':'support_postfit_KL','fitted_KL':kl}
    folder=Path(r['checkpoint'])
    for name,h in r['checkpoint_sha256'].items():
        if digest(folder/name)!=h:
            raise ValueError('Depth checkpoint artifact changed')
    arm={'lora':str(folder/'peft'),'lora_id':2 if joint else 1,'fit_summary':str(p)}
    if joint:
        arm['exit']=str(folder/'exit.pt')
    return arm,{'fitted_KL':kl,'chosen_scale':r['chosen_scale'],'summary_sha256':digest(p)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--last2')
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    opts={'base':{}}
    reports={}
    if not a.last2:
        for arm,source in [('exit32','turn38_exit32_calibrated'),('exit64','turn38_exit64')]:
            spec,info=exit_entry(a.results,source)
            reports[arm]=info
            if spec: opts[arm]=spec
    depth=[('last2_exit32',a.last2,True)] if a.last2 else [('full_peft','full_peft',False)]
    for arm,source,joint in depth:
        spec,info=depth_entry(a.results,source,joint)
        reports[arm]=info
        if spec: opts[arm]=spec
    atomic_json(a.out/'requested_specs.json',opts)
    atomic_json(a.out/'training_eligibility.json',{'arms':reports,'requested_for_common_guard':list(opts),'dev_used':False})
    print({name:reports[name] for name in opts if name!='base'})


if __name__=='__main__':
    main()
