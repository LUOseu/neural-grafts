#!/usr/bin/env python3
"""Reindex immutable old/new support ballots into one complete Level 5 support bank."""

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from contrastive_campaign import save_npz
from formal_discovery import atomic_json, digest, read_json
from math_pilot import validate_manifest


def read_source(directory, manifest_path, panel, destination):
    summary = read_json(directory/'summary.json')
    contract_file = directory/'contract.json'
    contract = read_json(contract_file)
    questions = validate_manifest(read_json(manifest_path), panel)
    if (summary['status'] != 'COMPLETE' or summary['contract_sha256'] != digest(contract_file)
            or contract['panel'] != panel or contract['draws'] != 8 or contract['questions'] != len(questions)
            or contract['split_sha256'] != digest(manifest_path)):
        raise ValueError(f'Incomplete or incompatible source capture {directory}')
    by_id = {r['source_row_id']:(i,r) for i,r in enumerate(questions)}
    wanted = {}
    for target,row in destination.items():
        original, entry = by_id[row['source_row_id']]
        if entry != row:
            raise ValueError('Reused support ID does not map to the original prompt and answer')
        wanted[original] = target
    seen, output = set(), {}
    schema = None
    for name, hashes in sorted(summary['covered_file_hashes'].items()):
        ballot_path, feature_path = directory/'ballots'/f'{name}.json', directory/'features'/f'{name}.npz'
        if digest(ballot_path) != hashes['ballots_sha256'] or digest(feature_path) != hashes['features_sha256']:
            raise ValueError(f'Mismatched frozen hashes in {name}')
        batch = read_json(ballot_path)
        if batch['features_sha256'] != hashes['features_sha256']:
            raise ValueError(f'Ballot receipt and summary disagree about features at {name}')
        rows = batch['rows']
        with np.load(feature_path,allow_pickle=False) as arrays:
            current = {site:arrays[site] for site in arrays.files}
            shapes = {site:(matrix.shape[1:],matrix.dtype) for site,matrix in current.items()}
            if schema is None:
                schema = shapes
            if shapes != schema or any(len(matrix) != len(rows) for matrix in current.values()):
                raise ValueError('Support feature dimensions changed inside a frozen capture')
            for n,row in enumerate(rows):
                member,question = row['member'],row['q']
                if (member,question) in seen:
                    raise ValueError('Source question and draw occurred more than once')
                seen.add((member,question))
                if question in wanted:
                    q = wanted[question]
                    output[member,q] = (row|{'q':q},{site:array[n].copy() for site,array in current.items()})
    if seen!={(member,q) for member in range(8) for q in range(len(questions))}:
        raise ValueError('Original draw coverage is incomplete')
    return output, contract, {'contract_sha256':digest(contract_file),'summary_sha256':digest(directory/'summary.json'),
                              'source_split_sha256':digest(manifest_path),
                              'source_questions':len(questions),'retained_questions':len(wanted),
                              'runtime_sha256':contract['code_sha256']['contrastive_runtime.py'],
                              'stream':contract['stream']}


def run(args):
    target_file = read_json(args.manifest)
    target = validate_manifest(target_file, 'support')
    if any(r['level']!=5 for r in target):
        raise ValueError('Merged bank requires only Level 5 questions')
    extra_manifest = read_json(args.extra_manifest)
    if target_file['provenance']['parent_formal_split_sha256']!=extra_manifest['provenance']['parent_formal_split_sha256']:
        raise ValueError('New support manifests do not share the same parent split')
    original, old, original_hashes = read_source(args.original,args.original_manifest,'support',dict(enumerate(target[:40])))
    extra, new, extra_hashes = read_source(args.extra,args.extra_manifest,'support-extra',dict(enumerate(target[40:],40)))
    freeze = ('model_config_sha256','context_max_position_embeddings','temperature','top_p','max_new_tokens',
              'replay_prefix_tokens','seed','draws','sites','feature_markers')
    if (any(old[key]!=new[key] for key in freeze) or old['stream']==new['stream']
            or any(old['code_sha256'][name]!=new['code_sha256'][name]
                   for name in ('math_pilot_data.py','legacy_math_judge'))):
        raise ValueError('Generation or judging changed between support captures')
    expected = [(member,q) for member in range(8) for q in range(len(target))]
    data = original|extra
    if set(data)!=set(expected) or set(original)&set(extra):
        raise ValueError('The merged assignments do not provide one ballot per ticket')
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    contract = {k:new[k] for k in freeze}|{
        'protocol':'qwen_base_math_l5_merged_support120x8_v1','panel':'support','questions':len(target),
        'split_sha256':digest(args.manifest),'source_streams':{'original':original_hashes,'extra':extra_hashes},
        'merge_policy':'Frozen L5 source qids remapped to final split. Only original emitted rows and original feature values.',
        'q_order':'40 original support questions then 80 new official train questions',
        'merge_code_sha256':digest(Path(__file__))}
    path = out/'contract.json'
    if path.is_file() and read_json(path)!=contract:
        raise ValueError('Refusing to change the already pinned merge protocol')
    atomic_json(path,contract)
    batches, by_level = {}, Counter()
    for start in range(0,len(expected),16):
        name = f'{start:06d}'
        items = [data[key] for key in expected[start:start+16]]
        rows = [r for r,_ in items]
        by_level.update(row['outcomes']['2048']['normalized_kind'] for row in rows)
        matrices = {site:np.stack([sites[site] for _,sites in items]) for site in items[0][1]}
        ballot, feature = out/'ballots'/f'{name}.json', out/'features'/f'{name}.npz'
        save_npz(feature,matrices)
        feature_sha = digest(feature)
        atomic_json(ballot,{'rows':rows,'features_sha256':feature_sha,'source':'immutable reused old/new captures'})
        batches[name] = {'features_sha256':feature_sha,'ballots_sha256':digest(ballot)}
    summary = {'status':'COMPLETE','contract_sha256':digest(path),'covered_file_hashes':batches,
               'draws':8,'questions':len(target),'reused_ballots':len(original),'extra_ballots':len(extra),
               'normalized_kind_counts':dict(by_level),'new_merge_generation_s':0.}
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'progress.json',{'status':'COMPLETE','completed_ballots':len(expected),'total_ballots':len(expected)})
    print('MATH_LEVEL5_SUPPORT_MERGED',digest(out/'summary.json'),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original','original-manifest','extra','extra-manifest','manifest','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    if args.wait:
        while not (args.extra/'summary.json').is_file():
            time.sleep(30)
    run(args)


if __name__=='__main__':
    main()
