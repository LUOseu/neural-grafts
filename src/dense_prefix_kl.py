"""Fixed-prefix full-vocabulary KL with bounded accelerator projections.

Only per-position scalars leave the device. Each archived trajectory observed
by several banks reuses its two teacher-forced transformer forward passes.
"""

from collections import defaultdict
from contextlib import nullcontext
import math
from time import perf_counter

import numpy as np

MAX_ROW_CHUNK = 32


def _correlation(x, y):
    left, right = x - x.mean(), y - y.mean()
    norm = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / norm) if norm else None


def summarize_positions(rows, *, temperature, diagnostics=False):
    if not rows:
        raise ValueError('At least one fixed prefix position is required')
    per_q = defaultdict(list)
    for row in rows:
        per_q[row['q']].append(row)
    per_question_kl = [float(np.mean([row['kl'] for row in group])) for group in per_q.values()]
    result = {'base_to_deep_kl': float(np.mean(per_question_kl)),
              'argmax_flips': sum(row['argmax_flip'] for row in rows),
              'positions': len(rows), 'questions': len(per_q), 'temperature': temperature}
    if diagnostics:
        kl = np.asarray([row['kl'] for row in rows])
        entropy = np.asarray([row['entropy'] for row in rows])
        total = float(kl.sum())
        tail = {f'p{q}': float(np.percentile(kl, q)) for q in (50, 90, 95, 99)}
        tail['max'] = float(kl.max())
        descending = np.sort(kl)[::-1]
        for pct in (1, 5, 10):
            mass = float(descending[:math.ceil(len(kl)*pct/100)].sum())
            tail[f'top_{pct}_pct_mass_share'] = mass/total if total else 0.
        result.update(tail=tail, entropy_kl_pearson=_correlation(entropy, kl), position_rows=rows,
                      by_question={str(q): {'positions':len(group),'mean_kl':per_question_kl[i],
                          'max_kl':max(row['kl'] for row in group),
                          'argmax_flips':sum(row['argmax_flip'] for row in group),
                          'entropy_kl_pearson':_correlation(
                              np.array([row['entropy'] for row in group]),
                              np.array([row['kl'] for row in group]))}
                          for i,(q,group) in enumerate(per_q.items())})
    return result


def _measure_trajectory(runtime, panel, question, tokens, positions, action, temperature, row_chunk,
                        force_recompute):
    torch, model = runtime.torch, runtime.model
    encoded = runtime.tokenizer([runtime.prompts[panel][question]], return_tensors='pt',
                                padding=False, add_special_tokens=False)
    prompt_ids = encoded.input_ids[0, encoded.attention_mask[0].bool()].tolist()
    start = len(prompt_ids)-1
    token_ids = prompt_ids + list(tokens[:max(positions)])
    context_limit = getattr(model.config, 'max_position_embeddings', None)
    if start < 0 or isinstance(context_limit, int) and len(token_ids) > context_limit:
        raise ValueError('Empty prompt or matched prefix exceeds the model context')
    input_ids = torch.tensor([token_ids], device=runtime.device)
    attention_mask = torch.ones_like(input_ids)
    selected = torch.tensor([start+offset for offset in positions], device=runtime.device)
    head = model.get_output_embeddings()
    steering, lowrank = action.get('steering'), action.get('lowrank')

    def read_hidden():
        trace = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return trace.last_hidden_state[0, selected]

    recompute = bool(steering or lowrank or force_recompute)
    scalars = []
    with torch.inference_mode():
        base = read_hidden()
        if recompute:
            with runtime._interventions(lowrank=lowrank), runtime._teacher_steering(steering, start):
                treated = read_hidden()
        else:
            treated = base
        for i in range(0, len(positions), row_chunk):
            block = slice(i, i+row_chunk)
            left = head(base[block]).float()
            output = action.get('output_control')
            with (runtime._interventions(output_control=output) if output is not None else nullcontext()):
                right = head(treated[block]).float()
            flip = left.argmax(dim=-1) != right.argmax(dim=-1)
            log_p = torch.log_softmax(left / temperature, dim=-1)
            log_q = torch.log_softmax(right / temperature, dim=-1)
            p = log_p.exp()
            kl = (p*(log_p-log_q)).sum(dim=-1).clamp_min(0.)
            entropy = -(p*log_p).sum(dim=-1)
            scalars.append(torch.stack((kl, entropy, flip), dim=1))
        result = torch.cat(scalars).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite fixed-prefix scalar diagnostic')
    return {offset: {'q':question, 'position':offset, 'kl':float(kl), 'entropy':float(entropy),
                     'argmax_flip':bool(flip)}
            for offset,(kl,entropy,flip) in zip(positions,result)}, 2 if recompute else 1


def measure_banks(runtime, panel, banks, action, *, temperature=.6, row_chunk=32, diagnostics=False,
                  force_recompute=True):
    """Measure named banks; trajectory records are (question, full token IDs, positions)."""
    if (not banks or not 1 <= row_chunk <= MAX_ROW_CHUNK or type(row_chunk) is not int
            or not np.isfinite(temperature) or temperature <= 0 or
            set(action) - {'steering', 'lowrank', 'output_control'}):
        raise ValueError('Expected named banks, valid action, positive temperature and row block <=32')
    all_positions, bank_order = defaultdict(set), {}
    for name, prefixes in banks.items():
        if not prefixes:
            raise ValueError(f'Empty prefix schedule in {name}')
        selected = bank_order[name] = []
        for q, tokens, positions in prefixes:
            if (not isinstance(q, (int, np.integer)) or not 0 <= q < len(runtime.prompts[panel])
                    or len(positions) == 0 or any(not isinstance(p, (int, np.integer))
                        or not 0 <= p <= len(tokens) for p in positions)):
                raise ValueError('Invalid matched-prefix question or position')
            key = int(q), tuple(int(token) for token in tokens)
            all_positions[key].update(int(p) for p in positions)
            selected.extend((key, int(p)) for p in positions)
    started = perf_counter()
    observed, forwards = {}, 0
    for (q,tokens), positions in all_positions.items():
        values, count = _measure_trajectory(runtime,panel,q,tokens,sorted(positions),action,
                                            temperature,row_chunk,force_recompute)
        observed[q,tokens] = values
        forwards += count
    results = {name:summarize_positions([observed[key][p] for key,p in selected],
                                      temperature=temperature,diagnostics=diagnostics)
               for name,selected in bank_order.items()}
    return {'banks':results, 'measurement_wall_s':perf_counter()-started, 'trunk_forwards':forwards,
            'trajectories':len(all_positions),'tokens_projected':sum(map(len, all_positions.values())),
            'row_chunk':row_chunk,'force_recompute':force_recompute,
            'scope':'teacher-forced full-vocabulary KL(base||deep) before top-p; question-equal means'}


def measured_teacher_kl(runtime, panel, prefixes, action, *, temperature=.6, chunk=4, row_chunk=32,
                        diagnostics=False, force_recompute=True):
    """Drop-in calibration measurement; legacy chunk argument is accepted."""
    if chunk < 1:
        raise ValueError('Legacy chunk size must be positive')
    result = measure_banks(runtime,panel,{'measure':prefixes},action,temperature=temperature,
                           row_chunk=row_chunk,diagnostics=diagnostics,force_recompute=force_recompute)
    return result.pop('banks')['measure'] | result
