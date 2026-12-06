#!/usr/bin/env python3
"""Independently join and validate Track A warm-cost and raw token receipts."""

import argparse
from math import isclose
from pathlib import Path
import numpy as np
from formal_discovery import atomic_json, digest, read_json
from level5_wave_benchmark import request_seed

def verify(root, source_dir):
    final = root / 'summary.json'
    contract = read_json(root / 'contract.json')
    summary = read_json(final) if final.is_file() else None
    if summary is not None:
        assert summary['status'] == 'COMPLETE'
        assert summary['contract_sha256'] == digest(root / 'contract.json')
        assert summary['smoke_sha256'] == digest(root / 'smoke.json')
        assert summary['engine_sha256'] == digest(root / 'engine.json')
        assert summary['gpu_uuid'] == contract['gpu_uuid']
    sources = {'support': source_dir / 'math_l5_support120.json', 'dev': source_dir / 'math_l5_dev64.json'}
    out = {}
    for panel, manifest in sources.items():
        manifest_hash = digest(manifest)
        assert manifest_hash == contract['panels'][panel]['source_panel_sha256']
        panel_root = root / panel
        if not (panel_root / 'summary.json').is_file():
            continue
        p = read_json(panel_root / 'summary.json')
        if summary is not None:
            assert summary['panel_summary_sha256'][panel] == digest(panel_root / 'summary.json')
        qids = [r['source_row_id'] for r in read_json(manifest)[panel]]
        assert len(qids) == contract['panels'][panel]['questions']
        assert p['status'] == 'COMPLETE' and p['k'] == 12 and p['source_row_ids'] == qids
        assert p['source_panel_sha256'] == manifest_hash and p['formal_split_sha256'] == contract['formal_split_sha256']
        count = tokens = discarded = missing = 0
        warm = 0.
        coordinates = set()
        projection = ('entropy_trace_fp32', 'certainty_trace_fp32', 'chosen_raw_logprob_trace_fp32', 'raw_top_token_ids')
        for name, expected in p['receipt_sha256'].items():
            path = panel_root / 'receipts' / name
            assert expected == digest(path)
            data = read_json(path)
            assert data['panel'] == panel
            assert data['audit']['text_exact_decode_mismatch'] == 0
            expected_coords = {(q, s) for q in data['qids'] for s in range(12)}
            assert {(r['q'], r['slot']) for r in data['rows']} == expected_coords
            for r in data['rows']:
                q, s, n = r['q'], r['slot'], r['tokens']
                assert (q, s) not in coordinates and r['source_row_id'] == qids[q]
                coordinates.add((q, s))
                assert r['seed'] == request_seed(p['generation_seed'], q, s)
                assert n == len(r['token_ids']) and len(r['prompt_token_ids']) == r['prompt_tokens']
                assert all(len(r[key]) == n for key in projection)
                assert r['normalized_key'] == r['answer'] and r['normalized_correct'] is r['correct']
                assert r['decoded_text_exact_match']
                e, c, lp = np.asarray([r[key] for key in projection[:-1]], dtype=np.float64)
                assert all(np.isfinite(v).all() for v in (e, c, lp))
                assert e.min() >= -.0001 and c.min() >= -.0001 and lp.max() <= .0001
                onset = r['pre_boxed_step']
                assert onset is None or 0 <= onset < n
                if onset:
                    assert isclose(r['pre_boxed_self_certainty'], c[:onset].mean(), abs_tol=.0001)
                else:
                    assert r['pre_boxed_self_certainty'] is None
                    missing += 1
                discarded += r['discarded_async_post_stop_steps']
                count += 1
                tokens += n
            warm += data['gpu_wall_s']
        assert len(coordinates) == len(qids) * 12 == count
        assert tokens == p['generated_tokens'] and discarded == p['discarded_async_post_stop_steps']
        assert isclose(warm, p['gpu_wall_s'], abs_tol=1e-6)
        out[panel] = {'source_split_sha256': manifest_hash, 'summary_sha256': digest(panel_root / 'summary.json'),
                      'questions': len(qids), 'tickets': count, 'tokens': tokens, 'gpu_s': warm, 'gpu_h': warm / 3600.,
                      'discarded_async_tail': discarded, 'pre_boxed_missing': missing, 'tok_s': tokens / warm}
    smoke = read_json(root / 'smoke.json')['telemetry']['audit']
    report = {'status': 'COMPLETE' if summary is not None and set(out) == set(sources) else 'PARTIAL',
              'summary_sha256': digest(final) if summary is not None else None, 'gpu_uuid': contract['gpu_uuid'],
              'warm_cost': out, 'smoke_formula': smoke['formula_audit'], 'no_locked_data_read': True}
    return report



def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=here / 'gpu_runs/method_sprint/bks/token_telemetry_turn35')
    parser.add_argument('--source-dir', type=Path, default=here)
    args = parser.parse_args()
    report = verify(args.run, args.source_dir)
    atomic_json(args.run / 'cpu_receipt_audit.json', report)
    print(report)


if __name__ == '__main__':
    main()
