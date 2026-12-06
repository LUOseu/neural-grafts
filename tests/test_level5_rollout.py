import pytest

from level5_rollout import compare_second, run_stage


class Runtime:
    layers=(14,)
    contract={'seed':10}
    def __init__(self, fail=False):
        self.seen=[]
        self.fail=fail

    def generate(self, panel, requests, *, ticket_caps, stream, **kwargs):
        self.seen.extend((stream, m, q) for m,q in requests)
        if self.fail and requests[0][0] == 1:
            raise RuntimeError('interrupted')
        return [{'q':q,'member':m,'text':'2' if m==2 else '1',
                 'token_ids':list(range(min(3,allow))), 'tokens':min(3,allow), 'prompt_tokens':2,
                 'finish_reason':'stop' if allow>=3 else 'length', 'pre_boxed_step':1,
                 'pre_boxed_self_certainty':.5-m/10}
                for (m,q),allow in zip(requests,ticket_caps)], {}


def judge(text,item):
    return {'strict_answer':text,'strict_correct':text=='2',
            'normalized_key':text, 'normalized_correct':text=='2'}


def test_resumes_completed_slot_and_pads_after_budget(tmp_path):
    questions=[{'source_row_id':'q'}]
    options=dict(action_sha256='base', manifest_sha256='split', stage='second',
                 cap=4,budget=5,slots=4,grade_fn=judge)
    with pytest.raises(RuntimeError,match='interrupted'):
        run_stage(Runtime(fail=True),'dev',questions,tmp_path,**options)
    engine=Runtime()
    result=run_stage(engine,'dev',questions,tmp_path,**options)
    assert engine.seen==[(661,1,0)]
    assert result['generated_tokens']==5 and result['offers']==2
    assert [row['tokens'] for row in result['questions'][0]]==[3,2,0,0]
    assert [row['budget_abstention'] for row in result['questions'][0]]==[False,True,False,False]
    assert [row['dispatched'] for row in result['questions'][0]]==[True,True,False,False]
    with pytest.raises(ValueError,match='contract changed'):
        run_stage(engine,'dev',questions,tmp_path,**(options|{'action_sha256':'new'}))


def test_comparison_keeps_shared_initial_and_uncensored_coverage(tmp_path):
    questions=[{'source_row_id':'q0'},{'source_row_id':'q1'}]
    common=dict(action_sha256='base',manifest_sha256='split',cap=4,ingress=2,grade_fn=judge)
    shared=run_stage(Runtime(),'dev',questions,tmp_path/'shared',stage='shared',**common)
    second=run_stage(Runtime(),'dev',questions,tmp_path/'second',stage='second',budget=13,**common)
    report=compare_second(shared,second,second)
    assert report['comparison']['normalized_uniform']['accuracy_delta_pp']==0
    assert report['comparison']['normalized_uniform']['coverage_delta_pp']==0
    assert report['treated']['normalized_uniform']['coverage_pct']==100
    assert report['treated']['normalized_certainty']['zero_flip_replay']==0
    assert report['treated']['normalized_uniform']['winner_correct']==[False,False]
    assert report['treated']['cost']['second_generated_tokens']==24
    with pytest.raises(ValueError,match='matched frozen budget'):
        compare_second(shared,second,second | {'max_tokens_per_question':7})



def test_completed_summary_pins_every_receipt(tmp_path):
    from formal_discovery import atomic_json, read_json
    options = dict(action_sha256='base', manifest_sha256='split', stage='shared',
                   cap=4, slots=2, grade_fn=judge)
    questions=[{'source_row_id':'q'}]
    run_stage(Runtime(),'dev',questions,tmp_path,**options)
    receipt=tmp_path/'receipts/00_0000.json'
    data=read_json(receipt)
    data['rows'][0]['text']='modified'
    atomic_json(receipt,data)
    with pytest.raises(ValueError,match='changed after'):
        run_stage(Runtime(),'dev',questions,tmp_path,**options)


def test_second_stage_admits_predeclared_psv_members_and_temperatures(tmp_path):
    runtime=Runtime()
    observed=[]
    generate=runtime.generate

    def track(*args,temperature,logit_member,**kwargs):
        observed.append((temperature,logit_member))
        return generate(*args,**kwargs)

    runtime.generate=track
    run_stage(runtime,'dev',[{'source_row_id':'q'}],tmp_path,stage='second',
              action_sha256='frozenmembers',manifest_sha256='split',cap=4,budget=9,slots=2,
              action=[{'logit_member':3},{'logit_member':7}],temperature=[0.,.6],grade_fn=judge)
    assert observed==[(0.,3),(.6,7)]
