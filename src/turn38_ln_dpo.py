"""Question-balanced, length-normalized DPO on complete frozen completions."""

import math
from random import Random
from time import perf_counter

BETA = 10.
KL_CAP = .05
KL_TARGET = (.005, .03)


def choose_checkpoint(candidates, baseline):
    eligible = [r for r in candidates if math.isfinite(r['loss']) and math.isfinite(r['kl'])
                and r['loss'] < baseline and 0. <= r['kl'] <= KL_CAP]
    preferred = [r for r in eligible if KL_TARGET[0] <= r['kl'] <= KL_TARGET[1]]
    return min(preferred or eligible, key=lambda r: (r['loss'], r['kl'], r['epochs'], r['lr']), default=None)


def question_objective(torch, lengths, pair_rows, device, beta=BETA):
    counts = torch.as_tensor(lengths, dtype=torch.long, device=device)
    if not len(lengths) or min(lengths) <= 0 or not len(pair_rows) or not beta > 0.:
        raise ValueError('Length-normalized DPO needs nonempty paired completions')
    pairs = torch.as_tensor(pair_rows, dtype=torch.long, device=device)
    if pairs.shape != (len(pair_rows), 2) or min(min(p) for p in pair_rows) < 0 or max(max(p) for p in pair_rows) >= len(lengths):
        raise ValueError('Pair rows must reference the original completion stream')
    row_ids = torch.repeat_interleave(torch.arange(len(lengths), device=device), counts, output_size=sum(lengths))
    inv = counts.float().reciprocal()

    def objective(ratio):
        means = torch.zeros_like(inv).scatter_add_(0, row_ids, ratio) * inv
        margins = means[pairs[:, 0]] - means[pairs[:, 1]]
        loss = torch.nn.functional.softplus(-beta * margins).mean()
        slope = -beta * torch.sigmoid(-beta * margins) / len(pair_rows)
        row_grad = torch.zeros_like(inv).scatter_add_(0, pairs[:, 0], slope)
        row_grad.scatter_add_(0, pairs[:, 1], -slope)
        return loss, (row_grad * inv)[row_ids]

    return objective


def normalized_preference_coefficients(torch, ratio, lengths, pair_rows, beta=BETA):
    return question_objective(torch, lengths, pair_rows, ratio.device, beta)(ratio)


def pack_question_pairs(torch, pairs, slot_cache, device):
    slots = sorted({member for pair in pairs for member in pair})
    index = {slot: i for i, slot in enumerate(slots)}
    rows = [slot_cache[slot] for slot in slots]
    for row in rows:
        if len(row['target']) != row['total_tokens'] or row['positions'] != list(range(row['total_tokens'])):
            raise ValueError('Expected all original complete native tokens for each matched preference')
    h, target, prior_lz = (torch.cat([r[key] for r in rows]).to(device=device) for key in ('h', 'target', 'base_lz'))
    objective = question_objective(torch, [r['total_tokens'] for r in rows],
                                   [(index[a], index[b]) for a, b in pairs], device)
    return h, target, prior_lz, objective


def train_epoch(torch, head, params, cached_questions, optimizer, seed, progress=None):
    indexes = list(range(len(cached_questions)))
    Random(seed).shuffle(indexes)
    tokens = pairs_seen = 0
    losses, kls = [], []
    torch.cuda.synchronize()
    start = perf_counter()
    for index in indexes:
        q, pairs, cached_slots = cached_questions[index]
        h, target, logz, objective = pack_question_pairs(torch, pairs, cached_slots, head.weight.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            ratio, kl = head.streamed_gradient(h, target, logz, params, lambda v: objective(v)[1], 0.)
            torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=1.)
            optimizer.step()
            value, drift = float(objective(ratio)[0]), float(kl.mean())
        if not all(math.isfinite(v) for v in (value, drift)):
            raise ValueError(f'Nonfinite full-vocab statistics at q={q}')
        tokens += len(h)
        pairs_seen += len(pairs)
        losses.append(value)
        kls.append(drift)
        if progress and (len(losses) == 1 or len(losses) % 8 == 0):
            progress({'questions_done': len(losses), 'questions': len(indexes), 'pairs_seen': pairs_seen,
                      'distinct_completion_token_positions': tokens, 'latest_train_q_loss': value})
    torch.cuda.synchronize()
    return {'questions': len(cached_questions), 'pairs': pairs_seen,
            'distinct_completion_token_positions': tokens, 'optimizer_steps': len(losses),
            'q_macro_train_loss_at_update': sum(losses) / len(losses),
            'q_macro_train_kl_at_update': sum(kls) / len(kls), 'gpu_wall_s': perf_counter() - start}


def evaluate_preference(torch, head, params, cached_questions):
    losses = []
    for q, pairs, cached_slots in cached_questions:
        h, target, logz, objective = pack_question_pairs(torch, pairs, cached_slots, head.weight.device)
        ratio, _, _, _ = head.transformed_statistics(h, target, logz, params, head.latent(h, params))
        losses.append({'q': q, 'pairs': len(pairs), 'loss': float(objective(ratio)[0])})
    return {'q_macro_loss': sum(r['loss'] for r in losses) / len(losses), 'questions': losses}
