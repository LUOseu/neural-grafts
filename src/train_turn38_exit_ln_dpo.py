#!/usr/bin/env python3
"""Track B support-only Qwen low-rank Exit length-normalized DPO."""

import argparse
import fcntl
from pathlib import Path
from time import perf_counter

from cache_turn37_exit_features import (FEATURE_MICROBATCH, GPU_UUID, MODEL_SHA, TOKENIZER_SHA,
                                         batch_features, guard_gpu, save_torch)
from formal_discovery import atomic_json, digest, read_json
from train_turn37_exit_heads import kl_audit, read_cache
from turn37_data import load_data
from turn37_exit_heads import checkpoint, initialize
from turn38_ln_dpo import BETA, KL_CAP, KL_TARGET, choose_checkpoint, evaluate_preference, train_epoch

BANK_SHA = 'ac0e2ac0f758ec0e617a8f3dba9a1cc2db475ef0698da10def956b81edbaea25'
OLD_BANK_SHA = '37df2e3830da765c319a0953b97eb63a19f3aed85363415fa251fd3b876bcc8b'
COMMON_AUDIT_SHA = '4de5afdf935172ad5e5d56027b2cd2b7342221000e17684a396f6c598b81988a'
LRS = (.0005, .0015, .003)
MAX_PILOT_EPOCHS = 3


def provenance(args):
    if (digest(args.bank) != BANK_SHA or digest(args.old_bank) != OLD_BANK_SHA
            or digest(args.model / 'config.json') != MODEL_SHA or digest(args.model / 'tokenizer.json') != TOKENIZER_SHA):
        raise ValueError('Expected the frozen support pair banks and BKS 7B checkpoint/tokenizer')
    old, new = load_data(args.old_bank), load_data(args.bank)
    compare = lambda q: {key: value for key, value in q.items() if key != 'pairs'}
    if [compare(q) for q in old['questions']] != [compare(q) for q in new['questions']]:
        raise ValueError('Turn38 can only change pairs over the exact existing support tickets')
    counts = new['protocol']['pair_totals']
    if (counts['all']['pairs'], counts['all']['paired_questions'], counts['all']['paired_tokens']) != (417, 53, 565609):
        raise ValueError('The independent balanced-pair audit did not reproduce')
    return old, new


def full_slot(ticket, feature):
    return (feature is not None and feature['h'].dtype.__str__() == 'torch.bfloat16'
            and feature['positions'] == list(range(len(ticket['token_ids'])))
            and feature['target'].tolist() == ticket['token_ids'])


def supplement(torch, args, head, cache, questions):
    needed = {}
    reused = []
    for q in questions:
        original = {r['slot']: r for r in q['tickets']}
        for slot in sorted({slot for pair in q['pairs'] for slot in pair}):
            item = original[slot]
            if full_slot(item, cache[q['q']].get(slot)):
                reused.append((q['q'], slot, len(item['token_ids'])))
            else:
                needed.setdefault(q['q'], []).append(item | {'positions': list(range(len(item['token_ids'])))})
    patch = args.out / 'feature_patch'
    patch.mkdir(exist_ok=True)
    atomic_json(args.out / 'status.json', {'status': 'CACHE_PATCH', 'questions_needed': len(needed),
                'reused_completion_slots': len(reused),
                'missing_completion_slots': sum(map(len, needed.values()))})
    clock = perf_counter()
    receipts = {}
    if needed:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={'': 'cuda'},
                                                   attn_implementation='sdpa', local_files_only=True).eval()
        model.requires_grad_(False)
        for q in questions:
            rows = needed.get(q['q'])
            if rows is None:
                continue
            p = patch / f'q{q["q"]:04}.pt'
            if not p.exists():
                records = {}
                sorted_rows = sorted(rows, key=lambda r: len(r['token_ids']))
                with torch.inference_mode():
                    for i in range(0, len(sorted_rows), FEATURE_MICROBATCH):
                        records.update(batch_features(torch, model, head, q['prompt_token_ids'],
                                                      sorted_rows[i:i + FEATURE_MICROBATCH],
                                                      tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id))
                save_torch(torch, p, {'q': q['q'], 'source_row_id': q['source_row_id'], 'slots': records})
            stored = torch.load(p, map_location='cpu', weights_only=True)
            if (stored['q'], stored['source_row_id']) != (q['q'], q['source_row_id']) or any(
                    not full_slot(r, stored['slots'].get(r['slot'])) for r in rows):
                raise ValueError('Supplemental BF16 feature receipt disagrees with native completion')
            cache[q['q']].update(stored['slots'])
            receipts[p.name] = {'sha256': digest(p), 'q': q['q'], 'slots': sorted(stored['slots']),
                                'tokens': sum(len(r['token_ids']) for r in rows)}
            atomic_json(args.out / 'status.json', {'status': 'CACHE_PATCH', 'questions_needed': len(needed),
                        'questions_completed': len(receipts), 'new_tokens': sum(x['tokens'] for x in receipts.values())})
        del model
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    out = {'status': 'COMPLETE', 'reused_distinct_slots': len(reused), 'reused_distinct_tokens': sum(r[2] for r in reused),
           'generated_distinct_slots': sum(len(x['slots']) for x in receipts.values()),
           'generated_distinct_tokens': sum(x['tokens'] for x in receipts.values()),
           'gpu_wall_s': perf_counter() - clock, 'receipts': receipts}
    atomic_json(args.out / 'cache_patch_summary.json', out)
    return out


def params_for(torch, head, rank):
    return initialize(torch, 'rank', head.hidden, head.vocab, head.weight.device, rank=rank)


def run(args):
    import torch

    guard_gpu(torch)
    torch.set_float32_matmul_precision('highest')
    old, corpus = provenance(args)
    out = args.out
    contract = {'bank_sha256': BANK_SHA, 'old_bank_sha256': OLD_BANK_SHA,
                'old_cache_summary_sha256': digest(args.old_exit / 'cache/summary.json'), 'gpu_uuid': GPU_UUID,
                'model_config_sha256': MODEL_SHA, 'tokenizer_sha256': TOKENIZER_SHA,
                'rank': args.rank, 'learning_rates': list(LRS), 'max_pilot_epochs': MAX_PILOT_EPOCHS,
                'beta_eff': BETA, 'training_kl_coefficient': 0., 'kl_cap': KL_CAP,
                'preferred_kl_band': list(KL_TARGET), 'common_kl_audit_plan_sha256': COMMON_AUDIT_SHA,
                'scope': '96/24 support, within-question mean of all distinct pairs; one equal-weight optimization step per paired question. Complete completions in every pair.',
                'checkpoint_selector': 'lower q-macro heldout loss than neutral, with KL≤.05, prefer .005–.03 when feasible; minimum loss then lower KL, epochs, LR',
                'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in (
                    'train_turn38_exit_ln_dpo.py', 'turn38_ln_dpo.py', 'turn37_exit_heads_v2.py',
                    'cache_turn37_exit_features.py', 'train_turn37_exit_heads.py')}}
    if (out / 'contract.json').exists() and read_json(out / 'contract.json') != contract:
        raise ValueError('Refusing to change the Track B protocol')
    atomic_json(out / 'contract.json', contract)
    atomic_json(out / 'status.json', {'status': 'READ_CACHE'})
    arm_start = perf_counter()
    head, cache = read_cache(torch, args.old_exit, old, args.old_bank)
    questions = corpus['questions']
    timing = supplement(torch, args, head, cache, questions)
    all_units = [(q['q'], q['pairs'], cache[q['q']]) for q in questions if q['pairs']]
    calibration = [q for q in questions if q['split'] == 'calibration']
    validity = {q['q'] for q in calibration}
    fit = [item for item in all_units if item[0] not in validity]
    heldout = [item for item in all_units if item[0] in validity]
    zero = params_for(torch, head, args.rank)
    baseline = evaluate_preference(torch, head, zero, heldout)
    zero_kl = kl_audit(torch, head, zero, calibration, cache)
    if (abs(baseline['q_macro_loss'] - .69314718) > .0001 or zero_kl['audit_plan_sha256'] != COMMON_AUDIT_SHA
            or zero_kl['max_question_mean_policy_to_base_nats'] > .0001 or zero['B'].count_nonzero().item()):
        raise ValueError('Zero-update baseline failed its identical-support audit')
    candidates = []
    for lr in LRS:
        params = params_for(torch, head, args.rank)
        opt = torch.optim.Adam(params.values(), lr=lr, foreach=False)
        for epoch in range(1, MAX_PILOT_EPOCHS + 1):
            context = {'status': 'PILOT', 'lr': lr, 'epochs': epoch}
            atomic_json(out / 'status.json', context)
            fit_cost = train_epoch(torch, head, params, fit, opt, 38000 + epoch,
                                  lambda p: atomic_json(out / 'status.json', context | p))
            detail = evaluate_preference(torch, head, params, heldout)
            kl = kl_audit(torch, head, params, calibration, cache)
            row = {'lr': lr, 'epochs': epoch, 'loss': detail['q_macro_loss'],
                   'kl': kl['per_question_mean_policy_to_base_nats'], 'fit_epoch_cost': fit_cost,
                   'calibration_preference': detail, 'common_forward_kl': kl}
            candidates.append(row)
            atomic_json(out / 'pilot.json', {'baseline': baseline, 'candidates': candidates})
            print(context, 'loss', row['loss'], 'KL', row['kl'], fit_cost['gpu_wall_s'], flush=True)
    best = choose_checkpoint(candidates, baseline['q_macro_loss'])
    atomic_json(out / 'selection.json', {'chosen': best, 'baseline': baseline, 'candidate_count': len(candidates)})
    final = params_for(torch, head, args.rank)
    refit = []
    if best is not None:
        optimizer = torch.optim.Adam(final.values(), lr=best['lr'], foreach=False)
        for epoch in range(1, best['epochs'] + 1):
            context = {'status': 'REFIT', 'lr': best['lr'], 'epoch': epoch, 'epochs': best['epochs']}
            atomic_json(out / 'status.json', context)
            refit.append(train_epoch(torch, head, final, all_units, optimizer, 38011 + epoch,
                                     lambda p: atomic_json(out / 'status.json', context | p)))
            atomic_json(out / 'refit.json', {'epochs': refit})
    guard = kl_audit(torch, head, final, calibration, cache)
    drift = guard['per_question_mean_policy_to_base_nats']
    valid = best is not None and 0. < drift <= KL_CAP
    if best is not None and not valid:
        save_torch(torch, out / 'trial_over_kl.pt', checkpoint(final))
        final = zero
    candidate_path = out / 'checkpoints/exit_ln_dpo.pt'
    save_torch(torch, candidate_path, checkpoint(final))
    atomic_json(out / 'summary.json', {'status': 'COMPLETE', 'contract_sha256': digest(out / 'contract.json'),
                'checkpoint': {'path': str(candidate_path.relative_to(out)), 'sha256': digest(candidate_path)},
                'rank': args.rank, 'selected': best, 'untrained_fallback': not valid,
                'gpu_uuid': GPU_UUID, 'refit_epochs': refit, 'refit_kl_guard': guard,
                'exported_checkpoint_forward_kl': drift if valid else 0.,
                'exported_within_preferred_kl_band': valid and KL_TARGET[0] <= drift <= KL_TARGET[1],
                'pair_totals': corpus['protocol']['pair_totals'],
                'cache_patch': timing, 'allocated_gpu_wall_s': perf_counter() - arm_start})
    atomic_json(out / 'status.json', {'status': 'COMPLETE', 'rank': args.rank})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'bank', 'old-bank', 'old-exit', 'out'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    parser.add_argument('--rank', type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
