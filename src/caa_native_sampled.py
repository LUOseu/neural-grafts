"""Exploratory T=.6 common-sampler routing through the official CAA generation wrapper."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from time import perf_counter

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import grade
from output_control_fit import OutputController

TEMPERATURE = .6
TOP_P = .95
PANEL = tuple(range(16))
SLOTS = 2
SEED = 112803


@contextmanager
def sampled_wrapper(model):
    native, continuations = model.generate, []
    def generate(*args, **kwargs):
        result = native(*args, **(kwargs | {'do_sample':True,'top_k':0,'top_p':TOP_P,'temperature':TEMPERATURE}))
        offset = kwargs['inputs'].shape[-1]
        continuations.append(result[0,offset:].detach().cpu().tolist())
        return result
    model.generate = generate
    try:
        yield continuations
    finally:
        model.generate = native


def ticket(engine, q, slot, tokens, cap, *, positive=False):
    index = SEED + SLOTS*q + slot
    engine.torch.manual_seed(index)
    bridge = engine.bridge
    bridge.reset_all()
    if positive:
        bridge.set_add_activations(14,engine.vector)
    text = bridge.generate(engine.encode(engine.panels['dev'][q]['messages']).to(bridge.device),max_new_tokens=cap)
    continuation = text.rsplit('<|im_start|>assistant\n',1)[-1]
    continuation = continuation.replace('<|im_end|>','').replace('<|endoftext|>','').strip()
    return continuation, tokens[-1], index


def plurality(outcomes):
    result = {}
    for mode,key,flag in (('normalized','normalized_key','normalized_correct'),('strict','strict_answer','strict_correct')):
        decided = []
        for rows in outcomes:
            counts = Counter(row[key] for row in rows if row[key])
            winner = counts.most_common(1)[0][0] if counts else None
            decided.append(any(row[key] == winner and row[flag] for row in rows))
        result[mode] = decided
    return result


def run_sampled(engine, out, provenance):
    primary = read_json(out/'summary.json')
    fit = read_json(out/'compiler.json')
    if (primary['status'] != 'COMPLETE' or not primary['arms'] or primary['provenance'] != provenance
            or primary['compiler_sha256'] != digest(out/'compiler.json')):
        raise ValueError('Sampled follow-up requires an admitted primary compiler arm')
    for key in primary['arms']:
        if digest(out/f'{key}.npz') != fit['reports'][key]['artifact_sha256']:
            raise ValueError('Frozen compiler factors changed before the sampled follow-up')
    controllers = {key: (OutputController.load(out/f'{key}.npz'),fit['reports'][key]['support_calibration']['0.6']['scale'])
                   for key in primary['arms'] if fit['reports'][key]['support_calibration']['0.6']['matched']}
    ref = next(iter(primary['arms']))
    control = OutputController.load(out/f'{ref}.npz')
    torch = engine.torch
    outcomes, parity = {}, []
    with torch.inference_mode(), sampled_wrapper(engine.bridge.model) as emitted:
        for q in PANEL[:2]:
            _, a, _ = ticket(engine,q,0,emitted,32)
            with engine.output_hook(control,0.):
                _, b, _ = ticket(engine,q,0,emitted,32)
            parity.append(a == b)
        if not all(parity):
            atomic_json(out/'sampled_summary.json', {'status':'NO_OP_PARITY_FAILED','same_token_ids':parity})
            return
        for arm in ('base','caa_positive',*controllers):
            results, start = [], perf_counter()
            hook = engine.output_hook(*controllers[arm]) if arm in controllers else nullcontext()
            with hook:
                for q in PANEL:
                    question = engine.panels['dev'][q]
                    rows = []
                    for slot in range(SLOTS):
                        text, tokens, seed = ticket(engine,q,slot,emitted,2048,positive=arm=='caa_positive')
                        rows.append({'source_row_id':question['source_row_id'],'slot':slot,'seed':seed,
                                     'tokens':len(tokens),'text':text} | grade(text,question))
                    results.append(rows)
            winner = plurality(results)
            outcomes[arm] = {'results':results,'winner_correct':winner,'wall_s':perf_counter()-start,
                             'generated_tokens':sum(row['tokens'] for group in results for row in group),
                             'coverage_count':{mode:sum(any(row[mode+'_correct'] for row in group) for group in results)
                                               for mode in ('normalized','strict')}}
    base = outcomes['base']['winner_correct']
    for arm,result in outcomes.items():
        result['paired_against_base'] = {mode:paired(rows,base[mode]) for mode,rows in result['winner_correct'].items()}
        atomic_json(out/f'sampled_{arm}.json',result)
    atomic_json(out/'sampled_summary.json', {'status':'COMPLETE','scope':'exploratory first 16 dev questions, separate from native greedy',
        'questions':len(PANEL),'draws':SLOTS,'temperature':TEMPERATURE,'top_p':TOP_P,'top_k':0,
        'no_op_token_parity':parity,'provenance':provenance,'summary_primary_sha256':digest(out/'summary.json'),
        'arms':{arm:digest(out/f'sampled_{arm}.json') for arm in outcomes}})
