#!/usr/bin/env python3
"""Use independent archived base draws to calibrate the zero-hit rescue rate."""

from blackbox_factorial import replay
from blackbox_milestones import HERE, check_rescue
from formal_discovery import atomic_json, digest, read_json
from replay_sprint_ballots import cached_ballots


def prefix_questions(receipt, k):
    if not 0 < k <= receipt['k']:
        raise ValueError('A redraw prefix must fit in the full archived ballot box')
    temperature = receipt['temperature']
    cache = {(-1, i, temperature): rows for i, rows in enumerate(cached_ballots(receipt)[:k])}
    policy = {'temperature': temperature, 'tickets': [[-1, i] for i in range(k)]}
    result = replay(policy, cache, len(receipt['questions']))
    return [{'q': q, 'correct': win, 'full_answer_coverage': hit}
            for q, (win, hit) in enumerate(zip(result['winner_correct'], result['oracle_coverage']))]


def main():
    root = HERE / 'gpu_runs'
    source = [root / 'formal_seed2861', root / 'phase23/qwen7b_countdown_seed2']
    if read_json(source[0] / 'split.json') != read_json(source[1] / 'split.json'):
        raise ValueError('Independent draws must share an identical question split')
    if len({read_json(path / 'contract.json')['seed'] for path in source}) != 2:
        raise ValueError('Evaluate generated ballots with different precommitted RNG seeds')
    result = []
    for ref, other in (source, source[::-1]):
        first = ref / 'serving/base_k50_batched.json'
        second = other / 'serving/base_k50_batched.json'
        ref_ballots = read_json(first)
        redraw = read_json(second)
        if min(ref_ballots['k'], redraw['k']) != 50 or ref_ballots['temperature'] != redraw['temperature']:
            raise ValueError('Base redraws require two complete K=50 boxes at the same temperature')
        result.append({'reference_seed': read_json(ref / 'contract.json')['seed'],
                       'redraw_seed': read_json(other / 'contract.json')['seed'], 'temperature': redraw['temperature'],
                       'reference_sha256': digest(first), 'redraw_sha256': digest(second),
                       'prefix': {str(k): check_rescue(ref_ballots['questions'], prefix_questions(redraw, k))
                                  for k in (10, 20, 50)}})
    atomic_json(root / 'method_sprint/base_redraw_novel_rescue.json', {'results': result,
                'scope': 'Reciprocal matched-question baseline using fixed first K slots at the archived temperature; no tuning.'})


if __name__ == '__main__':
    main()
