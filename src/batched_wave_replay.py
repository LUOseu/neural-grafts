"""Offline reallocation of complete uniform Base ticket banks."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json


def winner(bank):
    answers=Counter(row['answer'] for row in bank if row['answer'])
    if not answers:
        return '',False
    answer=answers.most_common(1)[0][0]
    flags={bool(row['correct']) for row in bank if row['answer']==answer}
    if len(flags)!=1:
        raise ValueError('Same-q normalized answer has inconsistent correctness')
    return answer,flags.pop()


def observed(bank):
    if len(bank)!=4:
        raise ValueError('First wave must contain exactly four emitted tickets')
    counts=Counter(row['answer'] for row in bank if row['answer'])
    top=counts.most_common(2)
    lead=top[0][1] if top else 0
    margin=lead-(top[1][1] if len(top)>1 else 0)
    certainty=[row['certainty'] for row in bank if row['certainty'] is not None
               and top and row['answer']==top[0][0]]
    return lead,margin,float(np.mean(certainty)) if certainty else -np.inf


def allocation(banks,baseline,maximum,policy):
    n=len(banks)
    if not 4<baseline<maximum or any(len(row)<maximum for row in banks):
        raise ValueError('Invalid fixed or pooled horizon')
    if policy=='uniform':
        return [baseline]*n
    if policy.startswith('fixed_random_'):
        seed=int(policy.rsplit('_',1)[-1])
        order=np.random.default_rng(seed).permutation(n)
    else:
        def key(q):
            lead,margin,confidence=observed(banks[q][:4])
            # Easy = larger lead and count; only optional certainty breaks remaining ties.
            return (margin,lead,confidence if policy=='agreement_certainty' else 0.,q)
        order=sorted(range(n),key=key)
    remaining=n*(baseline-4)
    caps=[4]*n
    for q in order:
        extra=min(remaining,maximum-4)
        caps[q]+=extra
        remaining-=extra
    assert not remaining and sum(caps)==n*baseline
    return caps


def total_tokens(banks, caps):
    return sum(row['tokens'] for bank,k in zip(banks,caps) for row in bank[:k])


def simulate(banks,caps,budget=None):
    n=len(banks)
    stored=[[] for _ in banks]
    costs=[0]*n
    used=0
    partial=None
    for slot in range(max(caps)):
        for q,k in enumerate(caps):
            if slot>=k:
                continue
            row=banks[q][slot]
            if budget is None or used+row['tokens']<=budget:
                used+=row['tokens']
                costs[q]+=row['tokens']
                stored[q].append(row)
            else:
                left=budget-used
                if left>0:
                    partial={'q':q,'slot':slot,'tokens':left}
                    used+=left
                    costs[q]+=left
                break
        else:
            continue
        break
    answers=[winner(bank) for bank in stored]
    return {'accuracy_pct':100*np.mean([flag for _,flag in answers]),
        'coverage_pct':100*np.mean([any(row['correct'] for row in bank) for bank in stored]),
        'wins':[flag for _,flag in answers],'winners':[answer for answer,_ in answers],
        'tokens':used,'costs_by_question':costs,'complete_votes':[sum(row['tokens']>0 for row in bank) for bank in stored],
        'planned_q_vote_caps':caps,'allocated_offers':sum(caps),'budget_cut_ticket':partial,
        'wave1_calls':n*4,'wave2_calls':sum(caps)-n*4,
        'wave2_active_questions':sum(k>4 for k in caps)}


def certificate(banks,horizon,*,earliest_tie=False):
    """Certify after four votes against the frozen horizon and its answer tie rule."""
    saved=0
    emitted=0
    granted=[]
    for q,bank in enumerate(banks):
        lead,margin,_=observed(bank[:4])
        remaining=horizon-4
        prefix=Counter(row['answer'] for row in bank[:4] if row['answer'])
        enough=bool(lead and margin>remaining)
        if earliest_tie and prefix and margin==remaining:
            leader=prefix.most_common(1)[0][0]
            onset=list(prefix).index(leader)
            enough=not any(prefix[rival]+remaining>=lead for rival in list(prefix)[:onset])
        cutoff=4 if enough else horizon
        if winner(bank[:cutoff])[0]!=winner(bank[:horizon])[0]:
            raise ValueError('Fixed-horizon certificate flipped')
        saved+=horizon-cutoff
        emitted+=sum(row['tokens'] for row in bank[:cutoff])
        if enough:
            granted.append(q)
    full=total_tokens(banks,[horizon]*len(banks))
    return {'fixed_horizon':horizon,'questions':len(banks),'exit_after4':granted,
            'saved_offers':saved,'saved_tokens':full-emitted,'saved_token_pct':100*(full-emitted)/full,
            'flips':0,'proof':('uniform plurality with chronological first-answer tie rule; equality accepted only when no earlier rival could tie the leader'
                     if earliest_tie else 'strict uniform plurality margin > every unseen vote under fixed horizon')+
                    '; no extra draws elsewhere'}


POLICIES=('agreement','agreement_certainty')
FIXED=('uniform','fixed_random_105','fixed_random_441','fixed_random_773')


def choose(train,baseline,maximum,policies):
    return min(policies,key=lambda policy:(
        -simulate(train,allocation(train,baseline,maximum,policy))['accuracy_pct'],policy))


def experiment(train,test,baseline,maximum):
    selected=choose(train,baseline,maximum,POLICIES)
    strongest=choose(train,baseline,maximum,FIXED)
    plans={k:allocation(test,baseline,maximum,policy) for k,policy in
           (('uniform','uniform'),('strongest_fixed',strongest),('observed_policy',selected))}
    matched_budget=min(total_tokens(test,plan) for plan in plans.values())
    full={k:simulate(test,p) for k,p in plans.items()}
    token={k:simulate(test,p,budget=matched_budget) for k,p in plans.items()}
    first_wave=sum(row['tokens'] for bank in test for row in bank[:4])
    if first_wave>matched_budget or any(x['tokens']!=matched_budget for x in token.values()):
        raise ValueError('Budget must fully fund the shared first wave and match all dispatched candidate banks')
    for records in (full,token):
        for k,result in records.items():
            result['paired_pp_vs_uniform']=paired(result['wins'],records['uniform']['wins'])
            result['paired_pp_vs_strongest_fixed']=paired(result['wins'],records['strongest_fixed']['wins'])
    return {'train_n':len(train),'test_n':len(test),'fixed_k':baseline,'max_k':maximum,
        'chosen_from_train_only':selected,'strongest_fixed_from_train_only':strongest,
        'fixed_offer':full,'ex_post_common_token_budget':matched_budget,'fixed_token':token,
        'certificate':certificate(test,baseline),
        'chronological_tie_safe_certificate':certificate(test,baseline,earliest_tie=True),
        'fixed_offer_rule_sensitivity':{name:simulate(test,allocation(test,baseline,maximum,name))
                                        for name in POLICIES}}


def bank(rows,n,k):
    by=[[None]*k for _ in range(n)]
    for row in rows:
        q,m=row['q'],row['member']
        if m>=k:
            continue
        if not 0<=q<n or m<0 or by[q][m] is not None:
            raise ValueError('Duplicate or invalid archived ticket ID')
        by[q][m]=row
    if any(row is None for group in by for row in group):
        raise ValueError('Incomplete archived ticket bank')
    return by


def math_archive(root):
    source=root/'a6000/math_l5_support'
    contract=read_json(source/'contract.json')
    summary=read_json(source/'summary.json')
    if (summary['status']!='COMPLETE' or summary['contract_sha256']!=digest(source/'contract.json')
            or (contract['questions'],contract['draws'])!=(120,8)
            or (summary['reused_ballots'],summary['extra_ballots'])!=(320,640)):
        raise ValueError('Expected hash-verified merged L5 120×8 archive')
    ballots=[]
    for name,hashes in summary['covered_file_hashes'].items():
        path=source/'ballots'/f'{name}.json'
        if digest(path)!=hashes['ballots_sha256']:
            raise ValueError(f'L5 archive ballot hash mismatch at {path}')
        for row in read_json(path)['rows']:
            cell=row['outcomes']['2048']
            ballots.append({'q':row['q'],'member':row['member'],'answer':cell['normalized_key'],
                           'correct':cell['normalized_correct'],'tokens':cell['tokens'],
                           'certainty':cell['pre_boxed_self_certainty']})
    complete=bank(ballots,120,8)
    return complete[40:],complete[:40],digest(source/'summary.json')


def level5_dev_archive(root):
    run=root/'a6000'
    first=run/'level5_dev/shared/base_first'
    suffix=run/'level5_dev_v5/lora/free/base'
    frozen=read_json(first/'summary.json')
    rows=[]
    receipts={}
    for offset,path in ((0,first),(4,suffix)):
        status=read_json(path/'summary.json')
        if (status['status']!='COMPLETE' or status['manifest_sha256']!=frozen['manifest_sha256']
                or status['source_row_ids']!=frozen['source_row_ids'] or status['slots']!=4
                or status['contract_sha256']!=digest(path/'contract.json')):
            raise ValueError('MATH dev Base rollouts do not share one frozen manifest')
        touched=set()
        paid=[]
        for name,sha in status['receipt_sha256'].items():
            receipt=path/'receipts'/name
            if digest(receipt)!=sha:
                raise ValueError(f'MATH dev receipt changed: {receipt}')
            payload=read_json(receipt)
            for row in payload['rows']:
                rows.append({'q':row['q'],'member':offset+row['member'],'answer':row['normalized_key'],
                    'correct':row['normalized_correct'],'tokens':row['tokens'],
                    'certainty':row['pre_boxed_self_certainty']})
                touched.add((row['q'],row['member']))
                paid.append(row['tokens'])
        if len(touched)!=status['offers'] or sum(paid)!=status['generated_tokens']:
            raise ValueError('MATH dev physical ticket budget disagrees with receipts')
        for q in range(64):
            for member in range(4):
                if (q,member) not in touched:
                    rows.append({'q':q,'member':offset+member,'answer':'','correct':False,'tokens':0,'certainty':None})
        receipts[status['stage']]={name:status[name] for name in ('generation_wall_s','generated_tokens','offers',
                                      'never_dispatched','max_tokens_per_question')} | {'summary_sha256':digest(path/'summary.json')}
    return bank(rows,64,8),receipts



def markdown(report):
    lines=['# Batched wave escalation replay','',
      'All rows are archived Base draws. Calibration reads correctness only on separate fitting questions, and evaluation dispatch sees first-wave answers and certainty only. Vote offers and token-matched replay are separate. No GPU-hour extrapolation.','',
      '| Dataset / cap | Held-out n | Replay / policy | Score | Δ vs uniform | Δ vs frozen fixed | Tokens |',
      '|---|---:|---|---:|---:|---:|---:|']
    for label,run in report['results'].items():
        for variant in ('fixed_offer','fixed_token'):
            for name,cell in run[variant].items():
                lines.append(f'| {label} K{run["fixed_k"]}→{run["max_k"]} | {run["test_n"]} | {variant}/{name} | '
                             f'{cell["accuracy_pct"]:.2f}% | {cell["paired_pp_vs_uniform"]["accuracy_delta_pp"]:+.2f} pp | '
                             f'{cell["paired_pp_vs_strongest_fixed"]["accuracy_delta_pp"]:+.2f} pp | {cell["tokens"]:,} |')
    lines += ['', '## Exact fixed-horizon stop after the first four ballots', '',
        '| Dataset | Horizon | Strict exits | Chronological tie-safe exits | Tie-safe tokens saved | Flips |',
        '|---|---:|---:|---:|---:|---:|']
    for name,run in report['results'].items():
        strict,chron=(run[key] for key in ('certificate','chronological_tie_safe_certificate'))
        lines.append(f'| {name} | {run["fixed_k"]} | {len(strict["exit_after4"])} | {len(chron["exit_after4"])} | '
                     f'{chron["saved_token_pct"]:.2f}% | {chron["flips"]} |')
    lines += ['', 'The equal-margin refinement needs chronological first-answer priority. A rival first '
      'seen later cannot win a tie. A previously seen earlier rival must still be unable to tie. '
      'Neither certificate authorizes redirecting its unused budget under a new output horizon.', '',
      '## Scope and accounting', '',
      '- The MATH fit uses 80 extra support questions and evaluates 40 original support questions and the '
      '64 separate development questions. The latter uses the already capped Base suffix bank, including two '
      'virtual missing slots. It supports at most 8 total ballots. The original uncensored MATH L5 archive '
      'also supports only K8, so the largest adaptive condition is twice the second-wave extra, from 2 to 4.',
      '- Countdown fits on 64 questions and evaluates the first 20 complete slots on a separate 256-question bank. '
      'The comparison at K8 supports 2× and 3× increases in second-wave extras (up to K12/K16).',
      '- The ex-post token budget is the lowest realized cost among compared plans, fixed using lengths only. '
      'Both stages dispatch slot-major. A last partial ticket is charged and abstains. For actual deployment '
      'the batch budget would be externally set before wave 2.',
      '- Exact token match controls emitted token count only. GPU-hour depends on the measured online serving '
      'configuration, including active questions, padding, prompt reuse, prefill and wave barriers.', '',
      'Intervals, realized score and coverage changes, and source hashes are retained in the JSON.', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--countdown',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'gpu_runs/method_sprint')
    args=parser.parse_args()
    fit,test,sha=math_archive(args.root)
    report={'results':{'MATH L5':experiment(fit,test,6,8)},'data':{'math_support_summary_sha256':sha}}
    dev,receipts=level5_dev_archive(args.root)
    report['results']['MATH L5 dev capped suffix']=experiment(fit,dev,6,8)
    report['data']['math_dev_original_fixed8_stage_receipts']=receipts
    report['data']['math_dev_scope']='Two reported stages were physically separate, suffix cap 4096 created missing slots padded as abstentions, available bank supports only K<=8. Times are original fixed8 measurements.'
    if args.countdown:
        rows=read_json(args.countdown)
        fit,test=bank(rows['dev'],64,20),bank(rows['test'],256,20)
        report['results']['Countdown 2× second-wave']=experiment(fit,test,8,12)
        report['results']['Countdown 3× second-wave']=experiment(fit,test,8,16)
        report['data']['countdown_compact_archive_sha256']=digest(args.countdown)
        report['data']['countdown_receipt_sha256']=rows['receipt_sha256']
    atomic_json(args.root/'batched_wave_replay.json',report)
    (args.root/'batched_wave_replay.md').write_text(markdown(report))


if __name__=='__main__':
    main()
