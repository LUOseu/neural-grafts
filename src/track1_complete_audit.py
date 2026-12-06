#!/usr/bin/env python3
"""Publish a paired Track 1 receipt once all three exact-bank readers finish."""

import argparse
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json


def audit(run):
    sources={kind:run/kind/'summary.json' for kind in ('native','readout','cisc')}
    source_hashes={kind:digest(path) for kind,path in sources.items()}
    native,readout,cisc=(read_json(path) for path in sources.values())
    if any(row['status']!='COMPLETE' for row in (native,readout,cisc)):
        raise ValueError('Expected complete native, full-vocab and author CISC summaries')
    k20=native['arm_summary_sha256']['20']
    contract_path=run/'native'/'contract.json'
    native_contract=read_json(contract_path)
    if (native['contract_sha256']!=digest(contract_path) or any(
            reader['native_summary_sha256']!=source_hashes['native'] or reader['native_k20_summary_sha256']!=k20
            or reader['manifest_sha256']!=native_contract['manifest_sha256'] or reader['answer_regeneration']
            for reader in (readout,cisc))):
        raise ValueError('Native K20 provenance differs across readers')

    k20_path=run/'native'/'arms'/'k20'/'summary.json'
    winners=run/'native'/'arms'/'k20'/'winners.json'
    if k20!=digest(k20_path) or read_json(k20_path)['winners_sha256']!=digest(winners):
        raise ValueError('Native K20 winners lost immutable receipt provenance')
    voted=read_json(winners)
    ids=voted['question_ids']
    order=[q['source_row_id'] for q in cisc['results']]
    if len(ids)!=256 or len(set(ids))!=256 or order!=ids or ids!=native_contract['question_ids']:
        raise ValueError('Expected exactly 256 identically ordered frozen questions')

    for label,reader,key in (('readout',readout,'confidence_receipt_sha256'),('cisc',cisc,'receipt_sha256')):
        if set(reader[key])!={f'{q:04}.json' for q in range(256)}:
            raise ValueError(f'{label} reader did not commit exactly 256 receipts')
        if any(digest(run/label/'receipts'/name)!=checksum for name,checksum in reader[key].items()):
            raise ValueError(f'{label} reader receipt changed after completion')
    baseline=[bool(q['correct']) for q in voted['winners']]
    normalized_cisc=cisc['results']
    if any(len(q['ballots'])!=20 for q in normalized_cisc):
        raise ValueError('Official CISC did not retain all original twenty candidate slots')
    if ([q['normalized']['uniform'] or '' for q in normalized_cisc]!=[q['winner'] for q in voted['winners']]
            or [q['normalized']['uniform_correct'] for q in normalized_cisc]!=baseline):
        raise ValueError('Authorized CISC standardization changed the normalized K20 uniform baseline')
    replay=readout['readout_curve']['k20']
    if (replay['normalized_uniform']['winner_correct']!=baseline or any(replay[cell]['exact_flips'] for cell in
            ('normalized_uniform','normalized_certainty'))):
        raise ValueError('Archive replay changed the authoritative native baseline')
    weighted=replay['normalized_certainty']['winner_correct']
    author=[q['normalized']['cisc_correct'] for q in normalized_cisc]
    pct=lambda xs:100*sum(xs)/len(xs)
    return {'status':'COMPLETE','question_count':len(ids),'per_question_k':20,'manifest_sha256':native_contract['manifest_sha256'],
            'native_k20_summary_sha256':k20,'source_summary_sha256':source_hashes,
            'paired_normalized':{'cisc_vs_native_uniform':paired(author,baseline),
                                    'certainty_vs_native_uniform':paired(weighted,baseline),
                                    'cisc_vs_certainty':paired(author,weighted)},
            'score_pct_normalized':{'native_uniform':pct(baseline),'certainty':pct(weighted),'cisc':pct(author)},
            'cisc_author_native_judge_totals':cisc['totals']['native'],
            'measured_cost':{'native_k20_gpu_resident_h':native['arms']['20']['measured_gpu_resident_h'],
                'certainty_reader_gpu_h':readout['reader_cost']['one_card_reader_gpu_h'],
                'cisc_reader_gpu_h':cisc['cost']['one_card_reader_gpu_h'],
                'native_k20_plus_certainty_gpu_h':readout['reader_cost']['native_k20_plus_reader_gpu_resident_h'],
                'native_k20_plus_cisc_gpu_h':cisc['cost']['native_k20_plus_reader_gpu_resident_h']},
            'readout_exact_bank_only':{'uniform_flips':replay['normalized_uniform']['exact_flips'],
                                       'certainty_flips':replay['normalized_certainty']['exact_flips']}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    atomic_json(args.out,audit(args.run))


if __name__=='__main__':
    main()
