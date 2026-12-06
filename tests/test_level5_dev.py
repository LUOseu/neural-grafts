from types import SimpleNamespace

import numpy as np

import level5_dev
import level5_teachers
from formal_discovery import atomic_json, read_json
from intervention_runtime import ProjectionDelta


def test_two_teacher_drivers_share_one_base_bank(tmp_path,monkeypatch):
    support_file=tmp_path/'support.json'
    dev_file=tmp_path/'dev.json'
    manifest={'parent_formal_split_sha256':'study'}
    def question(q):
        return {'problem':'Find the answer.', 'source_row_id':str(q),'level':5,
                'messages':[{'role':'user','content':'Find the answer.'}],'ground_truth':'1'}
    atomic_json(support_file,{'support':[question(i+200) for i in range(120)],'provenance':manifest})
    atomic_json(dev_file,{'dev':[question(i) for i in range(64)],'provenance':manifest})
    atomic_json(tmp_path/'config.json',{})
    calls=[]
    class Runtime:
        contract={'seed':991823}
        layers=(14,27)
        model=SimpleNamespace(config=SimpleNamespace(vocab_size=16))
        def generate(self,panel,assignments,*,stream,temperature,**kwargs):
            calls.extend((panel,stream,temperature,q) for _,q in assignments)
            return [{'member':m,'q':q,'tokens':2,'token_ids':[1,2],'finish_reason':'stop',
                     'text':r'\boxed{1}','answer':'1','correct':True,'pre_boxed_step':1,
                     'pre_boxed_self_certainty':2.} for m,q in assignments],{}
    monkeypatch.setattr(level5_dev,'runtime',lambda *_: Runtime())
    monkeypatch.setattr(level5_dev,'read_support',lambda *_:([],{}))
    steering={f'l{i}_{sign}':{'steering':{i:np.ones(8,np.float32)}} for i in (14,27)
              for sign in ('positive','negative','random')}
    monkeypatch.setattr(level5_dev,'reasoning_candidates',lambda *_:({'zero':{},**steering},{}))
    monkeypatch.setattr(level5_teachers,'calibrate_teacher',
                        lambda _r,_p,_s,a,**_: (a,{'scale':1.,'matched':True}))
    monkeypatch.setattr(level5_teachers,'lora_library',lambda *a,**k:{
        'synthetic':{'lowrank':{'proj':ProjectionDelta(np.ones((8,8)),np.ones((8,8)))}}})
    def prefix_fixture(rows,max_positions,**kwargs):
        return [(0,[1,2],[1])] if not rows else [(row['q'],row['token_ids'],[1]) for row in rows[:2]]
    monkeypatch.setattr(level5_dev,'select_prefixes',prefix_fixture)
    def fitted_fixture(_rt,action,*unused,**kwargs):
        return {'base':{},'deep':action,'rank0_fitted':{}},{'rank0_fitted':{
            'calibration':{'scale':1.,'matched':True},'factors_sha256':'1234'}}
    monkeypatch.setattr(level5_dev,'fit_output_ladder',fitted_fixture)
    args=SimpleNamespace(mode='shared',model=tmp_path,checkout=tmp_path,dev_manifest=dev_file,
                         support_manifest=support_file,support_run=tmp_path/'ready',shared=tmp_path/'shared',
                         out=tmp_path/'shared')
    level5_dev.run_command(args)
    from level5_rollout import STREAMS
    assert sum(x[1]==STREAMS['shared'] for x in calls)==64*4
    for role in ('residual','lora'):
        args.mode,args.out=role,tmp_path/role
        level5_dev.run_command(args)
        assert read_json(args.out/'summary.json')['status']=='COMPLETE'
    assert sum(x[1]==STREAMS['shared'] for x in calls)==64*4
    assert 'psv_greedy' in read_json((tmp_path/'lora'/'summary.json'))['paired_metrics']
