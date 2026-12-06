import pytest
from level5_wave_benchmark import (ARMS, assignments, audit_exact, benchmark_arm,
                                  certificate, request_seed)


def row(answer='a',correct=True,tokens=1,ids=None):
    return {'answer':answer,'correct':correct,'tokens':tokens,
            'token_ids':[1] if ids is None else ids,'prompt_tokens':5}


def test_ticket_seeds_shared_and_per_request_unique():
    assert assignments([0,2],0,2)==[(0,0),(1,0),(0,2),(1,2)]
    values=[request_seed(125,q,s) for q in range(64) for s in range(12)]
    assert len(values)==len(set(values))


def test_strict_certificate_does_not_grant_to_unanimity_at_k8_without_tie_proof():
    assert certificate([row()]*4,6)
    assert not certificate([row()]*4,8)
    assert not certificate([row('z',False),row(),row(),row()],6)


class Engine:
    def __init__(self,rows):
        self.rows=rows
        self.calls=[]
    def run(self,wanted):
        self.calls.append(wanted)
        return [(self.rows.get((q,slot),row())|{'q':q,'slot':slot}) for slot,q in wanted],.25,.32


def test_wave4_plus_4_has_identical_requests_and_seeds_to_batched_k8():
    a=benchmark_arm(Engine({}),'base_k8',2,2,32)
    b=benchmark_arm(Engine({}),'fixed4_plus4',2,2,32)
    assert a['tickets']==b['tickets']
    assert a['offer_count']==b['offer_count']==16
    assert a['generation_waves']==1 and b['generation_waves']==2


def test_exact_certificate_shadow_independent_and_all_requests_answerable():
    e=Engine({(1,0):row('z',False),(1,1):row('z',False)})
    live=benchmark_arm(e,'certified_k6',2,2,32)
    assert live['retired_after4']==[0]
    assert live['offer_count']==10
    assert live['service_wall_s']>=.64
    ref=benchmark_arm(e,'base_k6_reference',2,2,32)
    audited=audit_exact(e,live,ref,2,2,32)
    assert audited['status']=='PASS'
    assert audited['shadow_offer_count']==2
    assert audited['exact_winner_flips']==0
    assert audited['monolithic_ticket_token_mismatches']==0


def test_audit_detects_same_answer_but_distinct_token_replay():
    base=Engine({})
    changed=Engine({(0,4):row(ids=[2])})
    live=benchmark_arm(base,'certified_k6',1,1,32)
    reference=benchmark_arm(base,'base_k6_reference',1,1,32)
    audit=audit_exact(changed,live,reference,1,1,32)
    assert audit['exact_winner_flips']==0
    assert audit['monolithic_ticket_token_mismatches']==1
    assert audit['status']=='RUNTIME_MISMATCH'


def test_native_scheduler_steps_report_observed_fill_separately_from_submission():
    class Native(Engine):
        steps=[(1,1,128,1,0),(2,0,2,2,1),(0,0,0,0,0)]

    result=benchmark_arm(Native({}),'base_k4',1,1,8)['wave_rows'][0]
    assert result['nominal_ingress_fill']==.5
    assert result['native_scheduler']['average_native_fill_of_configured_max_seqs']==.1875
    assert result['native_scheduler']['decode_only_sequences_mean']==2.
    assert result['native_scheduler']['count_nonempty_native_steps']==2
    assert result['native_scheduler']['scheduled_tokens_total']==130
    assert result['native_scheduler']['preemptions']==1
