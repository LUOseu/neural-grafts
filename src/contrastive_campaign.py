#!/usr/bin/env python3
"""Forward-only spectral aggregation and residual steering on frozen reasoning splits."""

import argparse
from pathlib import Path
from time import perf_counter, time_ns
import fcntl
import os

import numpy as np

from blackbox_factorial import novel, paired
from formal_discovery import atomic_json, digest, read_json

LAYERS = (14, 20, 24, 27)
BETAS = (0., .25, .5, 1., 2.)
TEMPERATURES = {'countdown': .3, 'gsm8k': .6}
SITE_SUFFIXES = ('last', 'mean', 'think_end', 'answer_end')


def frozen_assignments(n, slots):
    return [(slot, q) for slot in slots for q in range(n)]


def feature_values(site, rows, features):
    if site == 'length_logprob':
        return np.array([(np.log1p(row['tokens']), row['mean_logprob']) for row in rows], dtype=np.float32)
    x = np.asarray(features[site], dtype=np.float32)
    if site.endswith(('_think_end', '_answer_end')):
        valid = np.isfinite(x).all(axis=1)
        last = features[site.rsplit('_', 2)[0]+'_last']
        return np.column_stack([np.where(valid[:, None], x, last), valid])
    return x


def save_npz(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('wb') as writer:
        np.savez(writer, **data)
    tmp.replace(path)


def capture(runtime, out, phase, panel, n, k, temperature, batch, stream, steering=None, cover=None, keep=True):
    assignments = frozen_assignments(n, range(k))
    result, files = [], []
    for start in range(0, len(assignments), batch):
        block = assignments[start:start+batch]
        stem = f'{start:06d}'
        path = out/'ballots'/phase/f'{stem}.json'
        trace = out/'hidden_features'/phase/f'{stem}.npz'
        if not path.is_file():
            tick = perf_counter()
            keys = None if cover is None else sorted(cover)
            rows, features = runtime.generate(panel, block, temperature=temperature, stream=stream, steering=steering,
                                             feature_keys=keys if keep else [])
            elapsed = perf_counter()-tick
            if [(row['member'], row['q']) for row in rows] != block:
                raise ValueError(f'Invalid ballot IDs for {phase}:{stem}')
            if keep:
                selected = features if cover is None else {key: val for key, val in features.items() if key in cover}
                save_npz(trace, selected)
            atomic_json(path, {'rows': rows, 'feature_sha256': digest(trace) if keep else None, 'gpu_s': elapsed})
        rec = read_json(path)
        if [(row['member'], row['q']) for row in rec['rows']] != block:
            raise ValueError(f'Incorrect ordered resume from {path}')
        if keep and not trace.is_file():
            raise ValueError(f'Missing committed feature archive at {trace}')
        result.extend(rec['rows'])
        files.append({'features': trace, 'receipt': path, 'gpu_s': rec['gpu_s']})
        atomic_json(out/'progress.json', {'status': 'RUNNING', 'phase': phase, 'completed_ballots': len(result),
                                           'target_ballots': len(assignments)})
    return result, files


def load_site(site, rows, files):
    if site == 'length_logprob':
        return feature_values(site, rows, {})
    needed = [site]
    if site.endswith(('_think_end', '_answer_end')):
        needed.append(site.rsplit('_', 2)[0]+'_last')
    arrays = {key: [] for key in needed}
    for file in files:
        with np.load(file['features'], allow_pickle=False) as archive:
            for key in needed:
                arrays[key].append(archive[key])
    return feature_values(site, rows, {name: np.concatenate(parts) for name, parts in arrays.items()})


def ballot_arrays(rows, n):
    if len(rows) % n:
        raise ValueError('Incomplete vote matrix')
    answers = np.array([r['answer'] for r in rows]).reshape(-1, n)
    labels = np.array([r['correct'] for r in rows], dtype=bool).reshape(answers.shape)
    return answers, labels


def vote_receipt(rows, n, score, beta, k):
    from contrastive_spectral import grouped_vote

    answers, labels = ballot_arrays(rows, n)
    scores = np.asarray(score).reshape(answers.shape)
    cert = grouped_vote(answers[:k], labels[:k], scores[:k], beta=beta)
    if cert['flips']:
        raise RuntimeError('Bounded future vote mass failed exact replay')
    wins, cov = cert['wins'], cert['coverage']
    return {'accuracy_pct': float(100*wins.mean()), 'coverage_pct': float(100*cov.mean()),
            'aggregation_loss_pp': float(100*(cov & ~wins).mean()), 'wins': wins.tolist(),
            'coverage': cov.tolist(), 'winner': cert['winner'].tolist(),
            'mean_certificate_calls': float(cert['calls'].mean()), 'zero_flips': cert['flips'],
            'unseen_vote_upper_mass': cert['max_weight'], 'policy_beta': beta}


def choose_probes(train, dev, panel_q):
    from contrastive_spectral import fit_probe_grid

    train_rows, train_files = train
    dev_rows, dev_files = dev
    flags = np.asarray([row['correct'] for row in train_rows], dtype=bool)
    qids = np.asarray([row['q'] for row in train_rows])
    contenders = []
    selected = {}
    sites = ('length_logprob', *(f'l{layer}_{suffix}' for layer in LAYERS for suffix in SITE_SUFFIXES))
    for site in sites:
        train_x, dev_x = load_site(site, train_rows, train_files), load_site(site, dev_rows, dev_files)
        # Fisher/ridge parameters are dimensionless relative to the support covariance scale.
        grid = fit_probe_grid(train_x, flags, qids, kinds=('fisher', 'ridge'), ridges=(.1, 1.),
                              ranks=(None,) if site == 'length_logprob' else (16, None))
        category = 'length_logprob' if site == 'length_logprob' else 'hidden'
        for key, model in grid.items():
            score = model.predict(dev_x)
            for beta in BETAS:
                record = vote_receipt(dev_rows, panel_q, score, beta, 20)
                row = {'site': site, 'kind': key[0], 'ridge': key[1], 'rank': key[2], 'beta': beta,
                       'accuracy_pct': record['accuracy_pct'], 'exact_flips': record['zero_flips'],
                       'mean_certificate_calls': record['mean_certificate_calls']}
                contenders.append(row)
                preference = (-row['accuracy_pct'], row['mean_certificate_calls'], row['beta'], site,
                              row['kind'], row['ridge'], row['rank'] or 0)
                if category not in selected or preference < selected[category][0]:
                    selected[category] = (preference, row, model)
    return selected, contenders



def choose_confidence(train_rows, dev_rows, n):
    # Same-pass KL(U||p), mean over generated steps. Freeze scale on support and beta on dev.
    values = np.array([r['self_certainty'] for r in train_rows])
    mean, scale = float(values.mean()), max(float(values.std()), 1e-6)
    score = (np.array([r['self_certainty'] for r in dev_rows])-mean)/scale
    trials = [vote_receipt(dev_rows, n, score, beta, 20) for beta in BETAS]
    best = min(trials, key=lambda r: (-r['accuracy_pct'], r['mean_certificate_calls'], r['policy_beta']))
    return {'mean': mean, 'scale': scale, 'beta': best['policy_beta'],
            'dev_accuracy_pct': best['accuracy_pct'], 'statistic': 'mean token-level KL(uniform||base softmax)'}


def archive_refs(out, dataset, test_q, test_wins, coverage):
    output = {}
    if not out:
        return output
    root = Path(out)
    if not (root/'split.json').is_file() or read_json(root/'split.json')['test'] != dataset:
        raise ValueError('Archived reference does not share the locked question panel')
    for arm in ('base_k50_batched', 'top10_uniform_exact', 'tandem10_uniform_exact'):
        receipt = root/'serving'/f'{arm}.json'
        if not receipt.is_file():
            continue
        rows = read_json(receipt)['questions']
        if [r['q'] for r in rows] != list(range(test_q)):
            raise ValueError(f'Archived question order differs at {receipt}')
        output[arm] = paired(test_wins, [r['correct'] for r in rows]) | {
            'receipt_sha256': digest(receipt), 'novel_rescue': novel(test_wins, coverage,
                                                            [r['full_answer_coverage'] for r in rows])}
    return output


def freeze(path, data):
    if path.is_file() and read_json(path) != data:
        raise ValueError(f'Frozen selection changed: {path}')
    atomic_json(path, data)


def steering_search(runtime, args, ndev, train, ntest, test_baseline, select_probe=None):
    from contrastive_steering import fit_basis, steering_candidates, payload

    train_rows, train_files = train
    support_features = {layer: load_site(f'l{layer}_mean', train_rows, train_files) for layer in LAYERS}
    labels = np.asarray([r['correct'] for r in train_rows], dtype=bool)
    question = np.asarray([r['q'] for r in train_rows])
    bases = fit_basis(support_features, labels, question, max_rank=8)
    proposals = [candidate for candidate in steering_candidates(bases, seed=args.seed, budget=12)
                 if candidate.id != 'zero']
    for layer, basis in bases.items():
        save_npz(args.out/f'steering_basis_l{layer}.npz', {'directions': basis.vectors})
    freeze(args.out/'steering_candidates.json', {'candidates': [c.to_json() for c in proposals],
           'basis': {str(layer): basis.to_json() for layer, basis in bases.items()}})
    n_support = 32
    d_initial = []
    for candidate in [None, *proposals]:
        ident = 'zero' if candidate is None else str(candidate.id)
        delta = None if candidate is None else payload(candidate, bases)
        rows, files = capture(runtime, args.out, f'steer_support_{ident}', 'support',
                             n_support, 1, 0., args.batch, 821, delta, keep=False)
        d_initial.append((float(np.mean([r['correct'] for r in rows])), ident, candidate))
    shortlist = sorted(d_initial[1:], key=lambda item: (-item[0], item[1]))[:4]
    d_dev = []
    for _, ident, candidate in [d_initial[0], *shortlist]:
        delta = None if candidate is None else payload(candidate, bases)
        rows, files = capture(runtime, args.out, f'steer_dev_{ident}', 'dev', ndev, 1, 0., args.batch, 822,
                             delta, keep=False)
        flags = [r['correct'] for r in rows]
        d_dev.append((float(np.mean(flags)), ident, candidate, flags))
    selected = min(d_dev, key=lambda item: (-item[0], item[2] is not None, item[1]))
    sr, ident, candidate, _ = selected
    delta = None if candidate is None else payload(candidate, bases)
    freeze(args.out/'steering_selection.json', {'winner': ident, 'method': 'dev greedy accuracy, zero retained on ties',
          'support_screen': [{'accuracy_pct': 100*x, 'candidate': y} for x, y, _ in d_initial],
          'dev_screen': [{'candidate': name, 'accuracy_pct': 100*acc,
                          'versus_zero': paired(flags, d_dev[0][3])} for acc, name, _, flags in d_dev],
          'gain_pp': 100*(sr-d_dev[0][0]), 'matched_baseline': 'zero', 'active': delta is not None})
    if candidate is not None:
        save_npz(args.out/'steering_direction.npz', {str(key): value for key, value in delta.items()})
    base_greedy, _ = capture(runtime, args.out, 'steer_test_zero_greedy', 'test', ntest, 1, 0., args.batch, 823, keep=False)
    steered_greedy = base_greedy
    if candidate is not None:
        steered_greedy, _ = capture(runtime, args.out, 'steer_test_selected_greedy', 'test', ntest, 1, 0., args.batch,
                                    823, delta, keep=False)
    k1_base = [r['correct'] for r in base_greedy]
    k1_steered = [r['correct'] for r in steered_greedy]
    if candidate is None:
        return {'status': 'COMPLETE', 'steering_accepted': False, 'base_greedy_accuracy_pct': 100*np.mean(k1_base),
                'greedy_contrast': paired(k1_steered, k1_base)}
    chosen = select_probe[1]['site']
    cover = {chosen, chosen.rsplit('_', 2)[0]+'_last'} if chosen.endswith(('_think_end', '_answer_end')) else {chosen}
    rows, files = capture(runtime, args.out, 'steer_test_selected_sampled', 'test', ntest, 20, TEMPERATURES[args.task],
                          args.batch, 813, delta, cover=cover)
    values = select_probe[2].predict(load_site(chosen, rows, files))
    outcomes = {'uniform': vote_receipt(rows, ntest, values, 0., 20),
                'spectral': vote_receipt(rows, ntest, values, select_probe[1]['beta'], 20)}
    for policy, outcome in outcomes.items():
        outcome['versus_same_run_base20'] = paired(outcome['wins'], test_baseline[policy]['wins'])
        outcome['references'] = archive_refs(args.references, runtime.split['test'], ntest, outcome['wins'], outcome['coverage'])
    return {'status': 'COMPLETE', 'steering_accepted': True, 'base_greedy_accuracy_pct': 100*np.mean(k1_base),
            'steered_greedy_accuracy_pct': 100*np.mean(k1_steered), 'greedy_contrast': paired(k1_steered,k1_base),
            'sampled': outcomes}


def run(args):
    from contrastive_runtime import ContrastiveRuntime

    split = read_json(args.split)
    if tuple(len(split[p]) for p in ('support','dev','test')) != (120,64,256):
        raise ValueError('Expected the frozen 120/64/256 split')
    split = {panel: split[panel] for panel in ('support','dev','test')}
    here = Path(__file__).resolve().parent
    config = {'model': args.model, 'official_checkout': str(args.checkout), 'seed': args.seed, 'task': args.task,
              'max_tokens': args.max_tokens, 'retain_raw_ballots': True}
    freeze(args.out/'contract.json', {'generation': config, 'model_config_sha256': digest(Path(args.model)/'config.json'),
           'judge_sha256': digest(args.checkout/'data_handlers'/f'{args.task}.py'), 'split_sha256': digest(args.split),
           'layers': list(LAYERS), 'batch': args.batch, 'support_temperature': .6, 'eval_temperature': TEMPERATURES[args.task],
           'support_draws': 8, 'dev_draws': 20, 'test_draws': 50,
           'source_sha256': {name: digest(here/name) for name in ('contrastive_campaign.py','contrastive_runtime.py',
                                                       'contrastive_spectral.py','contrastive_steering.py')}})
    tick = perf_counter()
    runtime = ContrastiveRuntime(config, split, layers=LAYERS)
    atomic_json(args.out/f'setup_{time_ns()}.json', {'allocated_gpu_s': perf_counter()-tick})
    train = capture(runtime, args.out, 'probe_support', 'support', 120, 8, .6, args.batch, 811)
    dev = capture(runtime, args.out, 'probe_dev', 'dev', 64, 20, TEMPERATURES[args.task], args.batch, 812)
    selected, contenders = choose_probes(train, dev, 64)
    confidence = choose_confidence(train[0], dev[0], 64)
    freeze(args.out/'probes_frozen.json', {'from': 'support fit, dev selection', 'selected': {
        cat: row | {'model': model.metadata()} for cat, (_, row, model) in selected.items()},
        'simple_confidence': confidence, 'dev_grid': contenders})
    for cat, (_, _, model) in selected.items():
        save_npz(args.out/f'probe_{cat}.npz', {'direction': model.direction, 'feature_center': model.feature_center,
                                             'location': model.location, 'scale': model.scale})
    winning = selected['hidden'][1]['site']
    cover = {winning}
    if winning.endswith(('_think_end', '_answer_end')):
        cover.add(winning.rsplit('_', 2)[0]+'_last')

    results = {}
    for k in (20, 50):
        test_rows, test_files = capture(runtime, args.out, 'probe_test', 'test', 256, k,
            TEMPERATURES[args.task], args.batch, 813, cover=cover)
        scores = {cat: model.predict(load_site(row['site'], test_rows, test_files))
                  for cat, (_, row, model) in selected.items()}
        result = {'uniform': vote_receipt(test_rows, 256, np.zeros(len(test_rows)), 0., k)}
        for cat, (_, row, _) in selected.items():
            result[cat] = vote_receipt(test_rows, 256, scores[cat], row['beta'], k)
        simple = (np.array([row['self_certainty'] for row in test_rows])-confidence['mean'])/confidence['scale']
        result['simple_confidence'] = vote_receipt(test_rows, 256, simple, confidence['beta'], k)
        if args.task == 'countdown':
            result['prompt_verifier_first'] = prompt_verifier(test_rows, split['test'])
        for row in result.values():
            row['versus_matched_uniform'] = paired(row['wins'], result['uniform']['wins'])
            row['references'] = archive_refs(args.references, split['test'], 256, row['wins'], row['coverage'])
        results[str(k)] = result
        if k == 50:
            for trial in results.values():
                for row in trial.values():
                    row['versus_same_run_base50'] = paired(row['wins'], result['uniform']['wins'])
        atomic_json(args.out/'spectral_summary.json', {'status':'COMPLETE' if k == 50 else 'K20_COMPLETE',
            'test_arms':results,
            'execution': 'Each ballot generated once with same-pass features. Exact stopping is replay.',
            'support_gpu_s': sum(x['gpu_s'] for x in train[1]), 'dev_gpu_s': sum(x['gpu_s'] for x in dev[1]),
            'test_gpu_s': sum(x['gpu_s'] for x in test_files)})
        if k == 20 and getattr(args, 'stop_after_k20', False):
            atomic_json(args.out/'progress.json', {'status':'K20_COMPLETE', 'phase':'probe_test'})
            return
        if k == 20:
            steering = steering_search(runtime,args,64,train,256,
                {'uniform': result['uniform'], 'spectral': result['hidden']},selected['hidden'])
            atomic_json(args.out/'steering_summary.json', steering)
    atomic_json(args.out/'progress.json', {'status':'COMPLETE'})


def prompt_verifier(rows, questions):
    arguments = ballot_arrays(rows, len(questions))
    targets = np.asarray([float(item['target']) for item in questions])
    answers, official = arguments
    numeric = np.asarray([[float(value) if value else np.nan for value in member] for member in answers])
    valid = np.abs(numeric-targets) < 1e-5
    if not np.array_equal(valid, official):
        raise ValueError('Public-target verification differs from the frozen Countdown judge')
    wins = valid.any(axis=0)
    calls = np.where(wins, valid.argmax(axis=0)+1, len(answers))
    lengths = np.asarray([row['tokens'] for row in rows]).reshape(valid.shape)
    return {'accuracy_pct': float(100*wins.mean()), 'coverage_pct': float(100*wins.mean()), 'aggregation_loss_pp': 0.,
            'wins': wins.tolist(), 'coverage': wins.tolist(), 'mean_calls': float(calls.mean()),
            'replay_generated_tokens': int(lengths[np.arange(len(answers))[:,None] < calls].sum()),
            'execution': 'First expression judged valid with prompt operands and target, replay on same ballots.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('split','checkout','out'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--task', choices=('countdown','gsm8k'), required=True)
    parser.add_argument('--seed', type=int, default=84631)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--stop-after-k20', action='store_true')
    parser.add_argument('--max-tokens', type=int, default=1024)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
