#!/usr/bin/env python3
"""Same-card MATH L5 dev/support control for entropy versus random fork positions."""

import argparse
from collections import Counter
import math
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace

from blackbox_factorial import paired
from contrastive_runtime import boxed_open_step
from formal_discovery import atomic_json, digest, read_json
from level5_gated_fork_turn35 import make_offers, score_arm, slot_parity, ticket_offer
from level5_synthesis_race import (
    DEV_SHA, MAX_NEW_TOKENS, SEED, TEMPERATURE, TOP_P, Engine, bucket, decision,
    dev_questions, plurality, prompt_record, request_seed,
)
from math_pilot_data import boxed_answer, normalized_grade

SUPPORT_SHA = '733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5'
SUPPORT_N, DEV_N = 120, 64
RAW_MIN_P = .05
LOG_MIN = math.log(RAW_MIN_P)
FORK_MIN, FORK_MAX = 16, 256
PER_PARENT = 3
RANDOM_POSITION_SEED = 360326
ARMS = ('base_k12', 'gated_resample', 'gated_random_pos_fork', 'gated_entropy_fork')


def panel_questions(support, dev):
    if digest(support) != SUPPORT_SHA:
        raise ValueError('Expected the exact frozen support120 digest before reading the file')
    artifact = read_json(support)
    rows = artifact['support']
    if (set(artifact) != {'support','provenance'} or len(rows) != SUPPORT_N
            or any(row['level'] != 5 for row in rows)):
        raise ValueError('Unexpected support-only MATH L5 export')
    merged = rows+dev_questions(dev)
    if len({q['source_row_id'] for q in merged}) != SUPPORT_N+DEV_N:
        raise ValueError('Support and dev overlap')
    return merged


def seed_q(q):
    if not 0 <= q < SUPPORT_N+DEV_N:
        raise ValueError('Unknown experiment question index')
    return DEV_N+q if q < SUPPORT_N else q-SUPPORT_N


def probability_positions(row, special, vocab_size):
    tokens = row['token_ids']
    entropy = row['entropy_trace_fp32']
    top = row['raw_top_token_ids']
    logp = row['raw_top_logprobs_fp32']
    if not len(tokens) == len(entropy) == len(top) == len(logp):
        raise ValueError('Fork eligibility requires full-length aligned top-ID probability traces')
    marker = row['pre_boxed_step']
    stop = len(tokens) if marker is None else marker
    options = {}
    for j in range(FORK_MIN,min(FORK_MAX,stop//2)):
        if not len(top[j]) == len(logp[j]) == 4:
            raise ValueError('Expected raw untempered Top4 probabilities at each fork position')
        legal = [(token,p) for token,p in zip(top[j],logp[j])
                 if 0 <= token < vocab_size and token != tokens[j] and token not in special and p >= LOG_MIN]
        if legal:
            options[j] = legal
    return options


def probability_jobs(q, base_prompt, parents, special, vocab_size, policy):
    if policy not in ('entropy','random') or [p['slot'] for p in parents] != list(range(len(parents))):
        raise ValueError('Expected chronological seed parents and a registered fork order')
    jobs = []
    for row in parents:
        candidates = probability_positions(row,special,vocab_size)
        positions = list(candidates)
        if policy == 'entropy':
            positions.sort(key=lambda j:(-row['entropy_trace_fp32'][j],j))
        else:
            random.Random(request_seed(RANDOM_POSITION_SEED,seed_q(q),row['slot'])).shuffle(positions)
        alternatives = [(j,token,logp) for j in positions for token,logp in candidates[j]][:PER_PARENT]
        offset = 4+PER_PARENT*row['slot']
        for rank in range(PER_PARENT):
            if rank >= len(alternatives):
                jobs.append(ticket_offer(q,offset+rank,base_prompt)|{'planned_parent_slot':row['slot']})
                continue
            j,token,logp = alternatives[rank]
            inherited = row['token_ids'][:j]+[token]
            job = ticket_offer(q,offset+rank,base_prompt+inherited,inherited=inherited,
                               parent_slot=row['slot'],fork_at=j)
            jobs.append(job|{'forced_raw_logprob':logp,'planned_parent_slot':row['slot'],
                             'eligible_positions':len(positions),'eligible_alternatives':sum(map(len,candidates.values()))})
    return jobs


def certainty_tie_winner(bank):
    counts = Counter(row['answer'] for row in bank if row['answer'])
    if not counts:
        return ''
    peak = max(counts.values())
    leaders = [answer for answer,count in counts.items() if count == peak]
    if len(leaders)==1:
        return leaders[0]
    by_answer = dict.fromkeys(leaders,-math.inf)
    for row in bank:
        key = row['answer']
        value = row.get('pre_boxed_self_certainty')
        if key in by_answer and value is not None and math.isfinite(value):
            by_answer[key] = max(value,by_answer[key])
    # max preserves insertion order on ties, including all-missing certainty.
    return max(by_answer,key=by_answer.get)


class ProbabilityEngine(Engine):
    def __init__(self, model, problems):
        super().__init__(model,problems)
        from token_telemetry_turn36 import NativeTokenTelemetry
        self.hooks = {top:NativeTokenTelemetry(SimpleNamespace(engine=self.native),top_k=top) for top in (0,4)}
        self.special = set(self.tokenizer.all_special_ids)
        self.vocab_size = self.tokenizer.vocab_size

    def dispatch(self, offers, *, top_k=0, reference_steps=0, telemetry=True, parents=None):
        if not offers:
            return [], {'requests':0,'generation_s':0.,'readout_s':0.,'generated_tokens':0,'inherited_tokens':0,
                        'logical_prompt_tokens':0,'native_cached_tokens':0,'telemetry_audit':None}
        params = [self.params(n=1, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=j['max_tokens'],
                              seed=request_seed(SEED,seed_q(j['q']),j['slot'])) for j in offers]
        prompts = [prompt_record(j['prompt_ids']) for j in offers]
        self.steps.clear()
        start = perf_counter()
        if telemetry:
            hook = self.hooks[top_k]
            with hook.record(reference_steps=reference_steps):
                results = self.native.generate(prompts,params,use_tqdm=False)
        else:
            results = self.native.generate(prompts,params,use_tqdm=False)
        generation = perf_counter()-start
        if len(results) != len(offers):
            raise ValueError('The vLLM engine returned a partial arm')
        rows = []
        for result,job in zip(results,offers):
            supplied = list(result.prompt_token_ids)
            if supplied != job['prompt_ids'] or len(result.outputs) != 1:
                raise ValueError('The native token input changed at dispatch')
            c, = result.outputs
            ids = list(c.token_ids)
            if len(ids)+len(job['inherited']) > MAX_NEW_TOKENS or len(ids) > job['max_tokens']:
                raise ValueError('The original per-ticket generation budget was exceeded')
            rows.append({'q':job['q'],'slot':job['slot'],'seed':request_seed(SEED,seed_q(job['q']),job['slot']),
                         'prompt_token_ids':supplied,'token_ids':ids,'tokens':len(ids),'text':c.text,
                         'finish_reason':c.finish_reason,'cached_tokens':getattr(result,'num_cached_tokens',None),
                         'fork_at':job['fork_at'],'parent_slot':job['parent_slot'],
                         'planned_parent_slot':job.get('planned_parent_slot'),
                         'forced_raw_logprob':job.get('forced_raw_logprob'),
                         'eligible_positions':job.get('eligible_positions'),
                         'eligible_alternatives':job.get('eligible_alternatives')})
        audit = hook.reconstruct(rows) if telemetry else None
        for row,job in zip(rows,offers):
            carried = job['inherited']
            if carried:
                row['continuation_text'] = row['text']
                combined = carried+row['token_ids']
                row['text'] = self.tokenizer.decode(combined,skip_special_tokens=True)
                start_box = boxed_open_step(self.tokenizer,combined,row['text'])
                # At the forced token, the conditioning prefix is still the seed's.
                source = parents[row['q']][row['parent_slot']]
                values = source['certainty_trace_fp32'][:len(carried)]+row['certainty_trace_fp32']
                row['pre_boxed_step_combined'] = start_box
                row['suffix_only_pre_boxed_self_certainty'] = row['pre_boxed_self_certainty']
                row['pre_boxed_self_certainty'] = math.fsum(values[:start_box])/start_box if start_box else None
            row['answer'] = normalized_grade(boxed_answer(row['text']),self.problems[row['q']]|{
                'ground_truth':''})['normalized_key']
            row['inherited_token_ids'] = carried
        cached = [r['cached_tokens'] for r in rows]
        return rows, {'requests':len(offers),'generation_s':generation,'readout_s':perf_counter()-start-generation,
                      'generated_tokens':sum(len(r['token_ids']) for r in rows),
                      'inherited_tokens':sum(len(r['inherited_token_ids']) for r in rows),
                      'logical_prompt_tokens':sum(len(r['prompt_token_ids']) for r in rows),
                      'native_cached_tokens':sum(cached) if all(x is not None for x in cached) else None,
                      'mean_scheduled_sequences':sum(self.steps)/len(self.steps),
                      'peak_scheduled_sequences':max(self.steps),'telemetry_audit':audit}


def warm_smoke(engine, inputs, output):
    small = make_offers(dict(list(inputs.items())[-4:]),range(2))
    for j in small:
        j['max_tokens'] = 128
    engine.reset_prefix()
    a,_ = engine.dispatch(small,telemetry=False)
    engine.reset_prefix()
    b,stat = engine.dispatch(small,top_k=4,reference_steps=10)
    parity = slot_parity(a,b)
    if parity['tokens'] or parity['answers']:
        raise ValueError(f'Presampler probability capture changes the smoke bank: {parity}')
    parent_bank = bucket(b,SUPPORT_N+DEV_N)
    offers = [job for q,ps in enumerate(parent_bank) if ps
              for job in probability_jobs(q,engine.base[q],ps,engine.special,engine.vocab_size,'entropy')
              if job['fork_at'] is not None][:4]
    if not offers:
        raise ValueError('The smoke did not exercise a legal probability-floor fork')
    for j in offers:
        j['max_tokens'] = 32
    c,suffix = engine.dispatch(offers,parents=parent_bank,reference_steps=4)
    if any(r['prompt_token_ids']!=j['prompt_ids'] or not r['inherited_token_ids'] for r,j in zip(c,offers)):
        raise ValueError('The native fork did not condition on the requested token IDs')
    atomic_json(output/'smoke.json',{'parity':parity,'telemetry':stat['telemetry_audit'],
                                       'suffix_probe':suffix,'fork_offers':offers})


def main_run(args):
    panel = panel_questions(args.support,args.dev)
    from token_telemetry_turn36 import __file__ as hook
    protocol = {'panel_sha256':{'support':SUPPORT_SHA,'dev':DEV_SHA}, 'panel_sizes':{'support':SUPPORT_N,'dev':DEV_N},
                'question_ids':[r['source_row_id'] for r in panel], 'runner_sha256':digest(__file__),
                'hook_sha256':digest(hook),'arm_order':list(ARMS),'first_k':4,'second_k':12,'base_k':12,
                'seed':SEED,'random_position_seed':RANDOM_POSITION_SEED,
                'seed_q':'dev uses local 0..63; support uses non-overlapping 64..183',
                'temperature':TEMPERATURE,'top_p':TOP_P,'max_new_tokens':MAX_NEW_TOKENS,
                'min_raw_probability':RAW_MIN_P,'top_alternatives_source':'raw untempered full-vocab normalized Top4',
                'frozen_positions':[FORK_MIN,FORK_MAX],
                'fork_rule':'For each parent, order its same probability-eligible positions by entropy or a uniform seeded permutation. Take highest-raw-prob eligible alternatives within a position, then advance to the next. Exactly three child slots, with fixed-position fresh fallback on shortfall. Duplicates across distinct parents are permitted and recorded.',
                'gate':'Four nonempty equal normalized answers. Chronological plurality over all available tickets.',
                'certainty_tie':'Max finite pre-box mean within each tied answer group, chronology on equals. A fork uses the inherited length scores under its original conditioning prefix and new suffix scores through the combined box boundary.',
                'anchor':'Independent native K12, no token telemetry. Same engine, prompt, seed coordinates, and GPU.',
                'time_scope':'Warm native single-batch anchor or contiguous first+second wave with telemetry and CPU normalized and optional tied selection. Cold across arms, retained APC between waves. No offline evaluation or receipts in the clock. GPU-h measured on the full mixed batch.',
                'locked_loaded':False}
    if args.out.exists():
        raise ValueError('Use a new attempt directory')
    atomic_json(args.out/'protocol.json',protocol)
    engine = ProbabilityEngine(args.model,[{k:r[k] for k in ('messages','problem')} for r in panel])
    inputs = dict(enumerate(engine.base))
    warm_smoke(engine,inputs,args.out)
    results, canonical, random_fork_slots = {}, None, None
    for arm in ARMS:
        atomic_json(args.out/'progress.json',{'status':'RUNNING','arm':arm,'done':list(results)})
        engine.reset_prefix()
        start = perf_counter()
        flat,head_stats = engine.dispatch(make_offers(inputs,range(12 if arm=='base_k12' else 4)),
                                          top_k=0 if arm=='base_k12' else 4,telemetry=arm!='base_k12')
        head = bucket(flat,len(panel))
        parity = None
        if arm=='base_k12':
            tail,tail_stats = [[] for _ in panel],None
        else:
            if canonical is None:
                canonical = flat
            parity = slot_parity(canonical,flat)
            if parity['tokens'] or parity['answers']:
                raise ValueError(f'Gated arms do not share the exact same first wave: {parity}')
            suffix = []
            for q,ps in enumerate(head):
                if decision(ps):
                    continue
                if arm=='gated_resample':
                    suffix.extend(make_offers({q:engine.base[q]},range(4,16)))
                else:
                    policy = 'random' if arm=='gated_random_pos_fork' else 'entropy'
                    suffix.extend(probability_jobs(q,engine.base[q],ps,engine.special,engine.vocab_size,policy))
            if arm!='gated_resample':
                statuses = [(j['q'],j['slot'],j['fork_at'] is not None) for j in suffix]
                if arm=='gated_random_pos_fork':
                    random_fork_slots = statuses
                if arm=='gated_entropy_fork' and statuses != random_fork_slots:
                    raise ValueError('The two position policies must consume identical restoration and fallback slots')
            second,tail_stats = engine.dispatch(suffix,parents=head)
            tail = bucket(second,len(panel))
        winners = [plurality([*a,*b]) for a,b in zip(head,tail)]
        ties = [certainty_tie_winner([*a,*b]) for a,b in zip(head,tail)]
        wall = perf_counter()-start
        outcomes = score_arm(panel,head,tail,winners)
        for q,(outcome,first,last,tie) in enumerate(zip(outcomes,head,tail,ties)):
            outcome.update(panel='support' if q<SUPPORT_N else 'dev',certainty_winner=tie,
                           certainty_correct=any(r['answer']==tie and r['correct'] for r in (*first,*last)))
        receipt = args.out/'arms'/f'{arm}.json'
        atomic_json(receipt,{'arm':arm,'first':head,'second':tail,'outcomes':outcomes,
                            'first_phase':head_stats,'second_phase':tail_stats,
                            'wall_s':wall,'first_wave_parity':parity})
        n = len(panel)
        correct = [o['correct'] for o in outcomes]
        results[arm] = {'acc':100*sum(correct)/n, 'strict_acc':100*sum(o['strict_correct'] for o in outcomes)/n,
                         'certainty_acc':100*sum(o['certainty_correct'] for o in outcomes)/n,
                         'coverage':100*sum(o['covered'] for o in outcomes)/n,
                         'first_uncovered':sum(not o['first_covered'] for o in outcomes),
                         'novel_candidates':sum(o['novel_candidate'] for o in outcomes),
                         'novel_winners':sum(o['novel_winner'] for o in outcomes),
                         'wall_s':wall,'gpu_h':wall/3600,
                         'generated_tokens':head_stats['generated_tokens']+(tail_stats['generated_tokens'] if tail_stats else 0),
                         'first_phase':head_stats,'second_phase':tail_stats,'first_wave_parity':parity,
                         'retired':sum(not b for b in tail) if tail_stats else None,
                         'real_forks':sum(r['fork_at'] is not None for b in tail for r in b),
                         'receipt_sha256':digest(receipt),'winner_flags':correct}
        atomic_json(args.out/'partial.json',{'device':engine.metadata,'arms':results})
        print(f"{arm} COMPLETE score {results[arm]['acc']:.2f} cover {results[arm]['coverage']:.2f} wall {wall:.2f}s",
              flush=True)
    compare = {arm:{ref:paired(row['winner_flags'],results[ref]['winner_flags']) | {
                         'relative_wall_saving':1-row['wall_s']/results[ref]['wall_s']}
                    for ref in ARMS if ref!=arm} for arm,row in results.items()}
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','device':engine.metadata,'arms':results,'comparisons':compare,
                                        'model_load_s':engine.setup_seconds,'warmup_s':engine.warmup_seconds,
                                        'protocol_sha256':digest(args.out/'protocol.json'),
                                        'smoke_sha256':digest(args.out/'smoke.json')})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','done':list(results)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('model','support','dev','out'):
        parser.add_argument(f'--{arg}', type=Path,required=True)
    main_run(parser.parse_args())
