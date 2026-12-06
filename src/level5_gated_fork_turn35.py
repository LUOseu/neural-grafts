#!/usr/bin/env python3
"""MATH L5 dev-only 4+8 resampling, strategy prompts and token-prefix branching."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest
from level5_synthesis_race import (
    DEV_SHA, MAX_NEW_TOKENS, SEED, TEMPERATURE, TOP_P, Engine, bucket, decision,
    dev_questions, plurality, prompt_record, request_seed,
)
from math_pilot_data import boxed_answer, grade, normalized_grade

STRATEGIES = (
    'Solve independently by algebraic simplification or explicit equations. Check the result in the original conditions.',
    'Solve independently by tracking valid cases, testing small instances when useful, and checking that the final cases are exhaustive.',
    'Solve independently by working backward from the target conditions or checking necessary and sufficient conditions.',
    'Solve independently by changing representation. Look for a geometric, combinatorial, or structural reformulation if the problem permits.',
)
ARMS = ('gated_resample', 'gated_diverse_strategy', 'gated_entropy_fork', 'base_k12')
MIN_FORK = 16
MAX_FORK = 256


def solve_variant(messages, variant):
    if messages[-1]['role'] != 'user' or not 0 <= variant < len(STRATEGIES):
        raise ValueError('Unexpected frozen chat template or strategy')
    return [*messages[:-1], messages[-1] | {
        'content':messages[-1]['content']+'\n\n'+STRATEGIES[variant]+r' Put the final answer in \boxed{...}.'}]


def select_fork(row, special, vocab_size):
    tokens = row['token_ids']
    entropy = row['entropy_trace_fp32']
    top = row['raw_top_token_ids']
    if not len(tokens) == len(entropy) == len(top):
        raise ValueError('Fork candidates require token-aligned presampler telemetry')
    marker = row['pre_boxed_step']
    boundary = len(tokens) if marker is None else marker
    upper = min(MAX_FORK, boundary//2)
    for j in sorted(range(MIN_FORK, upper), key=lambda k: (-entropy[k], k)):
        choices = [idx for idx in top[j] if 0 <= idx < vocab_size and idx != tokens[j] and idx not in special]
        if choices:
            return j, list(dict.fromkeys(choices))
    return None, []


def ticket_offer(q, slot, ids, *, inherited=None, parent_slot=None, fork_at=None):
    carried = [] if inherited is None else inherited
    return {'q':q,'slot':slot,'prompt_ids':ids,'inherited':carried,'parent_slot':parent_slot,'fork_at':fork_at,
            'max_tokens':MAX_NEW_TOKENS-len(carried)}


def make_offers(prompts, slots):
    return [ticket_offer(q,slot,ids) for q,ids in prompts.items() for slot in slots]


def fork_jobs(q, base_prompt, parents, special, vocab_size):
    jobs, used = [], set()
    for row in parents:
        point, alternatives = select_fork(row,special,vocab_size)
        if point is None:
            continue
        kept = row['token_ids'][:point]
        fresh = 0
        for new in alternatives:
            inherited = kept+[new]
            fingerprint = tuple(inherited)
            if fingerprint in used:
                continue
            used.add(fingerprint)
            jobs.append(ticket_offer(q,4+len(jobs),base_prompt+inherited,inherited=inherited,
                                     parent_slot=row['slot'],fork_at=point))
            fresh += 1
            if fresh == 2:
                break
    for slot in range(4+len(jobs),12):
        jobs.append(ticket_offer(q,slot,base_prompt))
    if len(jobs) != 8:
        raise ValueError('Expected exactly four parent slots and eight second-wave offers')
    return jobs


class BranchEngine(Engine):
    def __init__(self, model, problems):
        super().__init__(model,problems)
        from token_telemetry_turn35 import NativeTokenTelemetry
        self.hooks = {top:NativeTokenTelemetry(SimpleNamespace(engine=self.native),top_k=top) for top in (0,4)}
        self.special = set(self.tokenizer.all_special_ids)
        self.vocab_size = self.tokenizer.vocab_size
        self.end_marker = getattr(self.tokenizer,'eos_token_id',None)
        if self.end_marker is not None:
            self.special.add(self.end_marker)

    def dispatch(self, offers, *, top_k=0, reference_steps=0, telemetry=True):
        if not offers:
            return [], {'requests':0,'generation_s':0.,'readout_s':0.,'generated_tokens':0,'inherited_tokens':0,
                        'logical_prompt_tokens':0,'native_cached_tokens':0,'mean_scheduled_sequences':0.,
                        'peak_scheduled_sequences':0,'telemetry_audit':None}
        prompts = [prompt_record(j['prompt_ids']) for j in offers]
        params = [self.params(n=1, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=j['max_tokens'],
                              seed=request_seed(SEED,j['q'],j['slot'])) for j in offers]
        self.steps.clear()
        start = perf_counter()
        hook = self.hooks[top_k]
        if telemetry:
            with hook.record(reference_steps=reference_steps):
                output = self.native.generate(prompts,params,use_tqdm=False)
        else:
            output = self.native.generate(prompts,params,use_tqdm=False)
        generation = perf_counter()-start
        if len(output) != len(offers):
            raise ValueError('vLLM returned an incomplete offer bank')
        rows = []
        for out,job in zip(output,offers):
            if list(out.prompt_token_ids) != job['prompt_ids'] or len(out.outputs) != 1:
                raise ValueError('Native pretokenized input changed at dispatch')
            c, = out.outputs
            tok = list(c.token_ids)
            if len(tok) > job['max_tokens']:
                raise ValueError('Continuation exceeded its accounted cap')
            rows.append({'q':job['q'],'slot':job['slot'],'seed':request_seed(SEED,job['q'],job['slot']),
                         'text':c.text,'token_ids':tok,'tokens':len(tok),'finish_reason':c.finish_reason,
                         'prompt_tokens':len(job['prompt_ids']),'cached_tokens':getattr(out,'num_cached_tokens',None),
                         'fork_at':job['fork_at'],'parent_slot':job['parent_slot']})
        audit = hook.reconstruct(rows) if telemetry else None
        for row,job in zip(rows,offers):
            carried = job['inherited']
            if carried:
                row['continuation_text'] = row['text']
                row['text'] = self.tokenizer.decode(carried+row['token_ids'],skip_special_tokens=True)
            row['inherited_token_ids'] = carried
            row['answer'] = normalized_grade(boxed_answer(row['text']), self.problems[row['q']] | {
                'ground_truth':''})['normalized_key']
        cached = [r['cached_tokens'] for r in rows]
        return rows, {'requests':len(offers), 'generation_s':generation,
                      'readout_s':perf_counter()-start-generation,
                      'generated_tokens':sum(len(r['token_ids']) for r in rows),
                      'inherited_tokens':sum(len(r['inherited_token_ids']) for r in rows),
                      'logical_prompt_tokens':sum(len(j['prompt_ids']) for j in offers),
                      'native_cached_tokens':sum(cached) if all(x is not None for x in cached) else None,
                      'mean_scheduled_sequences':sum(self.steps)/len(self.steps),
                      'peak_scheduled_sequences':max(self.steps),'telemetry_audit':audit}


def compose_offers(engine, first, arm):
    work = []
    for q,bank in enumerate(first):
        if decision(bank):
            continue
        if arm == 'gated_entropy_fork':
            work.extend(fork_jobs(q,engine.base[q],bank,engine.special,engine.vocab_size))
        elif arm == 'gated_resample':
            work.extend(make_offers({q:engine.base[q]},range(4,12)))
        else:
            for i in range(4):
                ids = engine.template(solve_variant(engine.problems[q]['messages'],i))
                work.extend(make_offers({q:ids},range(4+2*i,6+2*i)))
    return work


def score_arm(dev, first, last, chosen):
    outcomes = []
    for item,a,b,winner in zip(dev,first,last,chosen):
        for row in (*a,*b):
            info = grade(row['text'],item)
            if info['normalized_key'] != row['answer']:
                raise ValueError('Gold-blind dispatch key changed in the offline judge')
            row.update(correct=info['normalized_correct'],strict_answer=info['strict_answer'],strict_correct=info['strict_correct'])
        bank = [*a,*b]
        strict = plurality(bank,'strict_answer')
        first_cover = any(r['correct'] for r in a)
        second_cover = any(r['correct'] for r in b)
        final = any(r['answer']==winner and r['correct'] for r in bank)
        outcomes.append({'source_row_id':item['source_row_id'], 'winner':winner, 'correct':final,
                         'first_covered':first_cover,'second_covered':second_cover,'covered':first_cover or second_cover,
                         'novel_candidate':not first_cover and second_cover,'novel_winner':not first_cover and final,
                         'strict_correct':any(r['strict_answer']==strict and r['strict_correct'] for r in bank)})
    return outcomes


def slot_parity(a,b):
    if [(r['q'],r['slot'],r['seed']) for r in a] != [(r['q'],r['slot'],r['seed']) for r in b]:
        raise ValueError('Repeated first-wave coordinate mismatch')
    return {'tokens':sum(x['token_ids'] != y['token_ids'] for x,y in zip(a,b)),
            'answers':sum(x['answer'] != y['answer'] for x,y in zip(a,b)),
            'total':len(a)}


def run(args):
    if args.out.exists():
        raise ValueError('A prior attempt exists; choose a separate output directory')
    dev = dev_questions(args.dev)
    from token_telemetry_turn35 import __file__ as hook_source
    protocol = {'dev_sha256':DEV_SHA, 'runner_sha256':digest(__file__),
                'hook_sha256':digest(hook_source),'arm_order':list(ARMS),'base_k':12,'first_k':4,'suffix_k':8,
                'telemetry_on_all_arms':True, 'top4_only_on_each_first_wave':True,
                'seed':SEED,'temperature':TEMPERATURE,'top_p':TOP_P,'full_public_output_cap':MAX_NEW_TOKENS,
                'stop_rule':'4/4 nonempty normalized exact equality. Chronological plurality over all 4+8 eligible ballots.',
                'fork_rule':'For each first-wave trajectory, select the highest raw entropy at position 16 <= j < min(256, first_box_or_length // 2) with legal alternatives in raw Top4. Exact original prefix plus one alternative token. Up to two unique alternatives per parent. Vacant slots fresh resample.',
                'time_scope':'Actual contiguous first and second wave end to end including telemetry, grouping/prompt assembly and decoding; excludes model warmup, offline gold evaluation, and disk receipts. Reset cache across arms, leave it in place from first wave to suffix.',
                'diverse_strategy':list(STRATEGIES),'locked_loaded':False}
    atomic_json(args.out/'protocol.json',protocol)
    engine = BranchEngine(args.model,[{k:r[k] for k in ('messages','problem')} for r in dev])
    inputs = dict(enumerate(engine.base))
    small = make_offers(dict(list(inputs.items())[:4]),range(2))
    for item in small:
        item['max_tokens'] = 128
    engine.reset_prefix()
    a,_ = engine.dispatch(small,telemetry=False)
    engine.reset_prefix()
    b,evidence = engine.dispatch(small,top_k=4,reference_steps=10)
    smoke = slot_parity(a,b)
    if smoke['tokens'] or smoke['answers']:
        atomic_json(args.out/'smoke.json',{'parity':smoke,'telemetry':evidence['telemetry_audit']})
        raise ValueError('Presampler telemetry changed seeded smoke trajectories')
    probe_offers = []
    for q, group in enumerate(bucket(b,len(dev))):
        if group:
            probe_offers.extend(j for j in fork_jobs(q,engine.base[q],group,engine.special,engine.vocab_size)
                                if j['fork_at'] is not None)
    if not probe_offers:
        raise ValueError('The smoke did not exercise pretokenized branch continuation')
    probe = probe_offers[:4]
    for offer in probe:
        offer['max_tokens'] = 32
    probe_rows, probe_stats = engine.dispatch(probe,reference_steps=4)
    if any(row['prompt_token_ids'] != job['prompt_ids'] or not row['inherited_token_ids']
           for row,job in zip(probe_rows,probe)):
        raise ValueError('Fork continuation did not preserve the supplied alternative prefix')
    atomic_json(args.out/'smoke.json',{'parity':smoke,'telemetry':evidence['telemetry_audit'],
                                       'suffix_probe':probe_stats,'probe_offers':probe})
    if args.smoke_only:
        atomic_json(args.out/'progress.json',{'status':'COMPLETE_SMOKE'})
        return

    results = {}
    canonical = None
    for arm in ARMS:
        atomic_json(args.out/'progress.json',{'status':'RUNNING','arm':arm,'wave':1,'done':list(results)})
        engine.reset_prefix()
        start = perf_counter()
        flat,head_stats = engine.dispatch(make_offers(inputs,range(12 if arm=='base_k12' else 4)),
                                          top_k=0 if arm=='base_k12' else 4)
        head = bucket(flat,len(dev))
        if canonical is None:
            canonical=flat
        parity = None if arm=='base_k12' else slot_parity(canonical,flat)
        if arm == 'base_k12':
            tail, tail_stats = [[] for _ in dev], None
        else:
            offers = compose_offers(engine,head,arm)
            second,tail_stats = engine.dispatch(offers)
            tail = bucket(second,len(dev))
        winners = [plurality([*a,*b]) for a,b in zip(head,tail)]
        wall = perf_counter()-start
        outcomes = score_arm(dev,head,tail,winners)
        receipt = args.out/'arms'/f'{arm}.json'
        atomic_json(receipt,{'arm':arm,'first':head,'second':tail,'outcomes':outcomes,
                            'first_phase':head_stats,'second_phase':tail_stats,
                            'wall_s':wall,'first_wave_parity':parity})
        n = len(dev)
        results[arm] = {'acc':100*sum(o['correct'] for o in outcomes)/n,
                         'strict_acc':100*sum(o['strict_correct'] for o in outcomes)/n,
                         'coverage':100*sum(o['covered'] for o in outcomes)/n,
                         'first_uncovered':sum(not o['first_covered'] for o in outcomes),
                         'novel_candidates':sum(o['novel_candidate'] for o in outcomes),
                         'novel_winners':sum(o['novel_winner'] for o in outcomes),
                         'first_uncovered_question_ids':[o['source_row_id'] for o in outcomes if not o['first_covered']],
                         'novel_winner_ids':[o['source_row_id'] for o in outcomes if o['novel_winner']],
                         'wall_s':wall,'gpu_h':wall/3600,
                         'generated_tokens':head_stats['generated_tokens']+(tail_stats['generated_tokens'] if tail_stats else 0),
                         'first_phase':head_stats,'second_phase':tail_stats,'first_wave_parity':parity,
                         'retired':sum(not b for b in tail) if tail_stats else None,
                         'real_forks':sum(r['fork_at'] is not None for b in tail for r in b),
                         'receipt_sha256':digest(receipt),
                         'winner_flags':[o['correct'] for o in outcomes]}
        atomic_json(args.out/'partial.json',{'device':engine.metadata,'arms':results})
        print(f"{arm} COMPLETE acc {results[arm]['acc']:.2f}, wall {wall:.2f}s",flush=True)
    compare = {arm:{ref:paired(row['winner_flags'],results[ref]['winner_flags']) | {
                         'relative_wall_saving':1-row['wall_s']/results[ref]['wall_s']}
                    for ref in ('gated_resample','base_k12') if ref!=arm} for arm,row in results.items()}
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','device':engine.metadata,'arms':results,'comparisons':compare,
                                        'model_load_s':engine.setup_seconds,'warmup_s':engine.warmup_seconds,
                                        'protocol_sha256':digest(args.out/'protocol.json'),
                                        'smoke_sha256':digest(args.out/'smoke.json')})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','done':list(results)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('model','dev','out'):
        parser.add_argument(f'--{arg}', type=Path,required=True)
    parser.add_argument('--smoke-only',action='store_true')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
