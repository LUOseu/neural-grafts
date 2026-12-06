import numpy as np

from intervention_runtime import ProjectionDelta
from math_output_controls import fit_output_ladder, paired_ladder_generation
from test_intervention_runtime import tiny_runtime


def run_tiny_ladder(out):
    runtime = tiny_runtime()
    runtime.prompts['dev'] = ['long', 'short']
    runtime.split['dev'] = [{}, {}]
    rng = np.random.default_rng(865)
    train = [(q, rng.integers(1,31,size=5).tolist(), [0,1,2,3,4,5])
             for q in (0,1) for _ in range(4)]
    dev = [(q, rng.integers(1,31,size=5).tolist(), [0,2,4,5]) for q in (0,1) for _ in range(2)]
    teachers = {'residual': {'steering': {0:rng.normal(size=16).astype(np.float32)*.3}},
                'unmerged_lora': {'lowrank': {'model.layers.0.self_attn.v_proj':
                                             ProjectionDelta(rng.normal(size=(8,16)),
                                                             rng.normal(size=(16,8)),scale=.05)}}}
    outcomes={}
    for name,teacher in teachers.items():
        policies, fit = fit_output_ladder(runtime,teacher,train,dev,out/name,rank=8)
        assert set(policies) == {'base','deep','rank0_random','rank0_fitted','rank8_conditional'}
        assert all(np.isfinite(row['calibration']['scale']) for row in fit.values())
        result = paired_ladder_generation(runtime,'dev',[0,1],policies,cap=3,budget=4,slots=2)
        assert result['shared_base']['offers']==4
        assert result['shared_base']['max_tokens_per_question']==6
        assert all(max(arm['tokens_by_question'].values())<=4 for arm in result['continuations'].values())
        assert not any(module._forward_hooks for module in runtime.model.modules())
        outcomes[name]={'controls':fit,'generated_tokens':{key: row['generated_tokens']
                               for key,row in result['continuations'].items()}}
    return outcomes


def test_closed_form_controls_run_in_real_cached_tiny_qwen(tmp_path):
    report = run_tiny_ladder(tmp_path)
    assert set(report)=={'residual','unmerged_lora'}
