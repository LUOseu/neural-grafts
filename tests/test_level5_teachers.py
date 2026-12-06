from types import SimpleNamespace

import numpy as np
import pytest

from level5_teachers import (calibrate_teacher, fixed_logit_members, load_teacher,
                             lora_library, save_teacher, scale_action, select_psv)


def test_lora_seed_and_rms_are_matched_without_materializing_weights():
    model = SimpleNamespace(get_submodule=lambda name: SimpleNamespace(in_features=11, out_features=9))
    runtime = SimpleNamespace(model=model)
    actions = lora_library(runtime, layers=(14,27), seeds=(7,), sigma=.001)
    name = 'model.layers.14.self_attn.v_proj'
    plus = actions['l14_s7_positive']['lowrank'][name]
    minus = actions['l14_s7_negative']['lowrank'][name]
    a = plus.scale * (plus.up @ plus.down)
    b = minus.scale * (minus.up @ minus.down)
    assert plus.down.shape == (8,11)
    assert plus.up.shape == (9,8)
    np.testing.assert_array_equal(a, -b)
    assert np.sqrt(np.mean(a*a)) == pytest.approx(.001, abs=1e-9)
    assert np.linalg.matrix_rank(a) <= 8


def test_teacher_calibration_and_archive_use_finite_grid(tmp_path):
    class Runtime:
        def matched_prefixes(self, panel, assignments, **action):
            assert panel == 'support'
            assert assignments == [(1,[2,3],[0,2])]
            shift = np.repeat(action['steering'][14][None,:], 2, axis=0)
            return dict(qids=np.array([1,1]), positions=np.array([0,2]),
                        base_logits=np.zeros_like(shift), centered_delta=shift)

    action = {'steering': {14:np.array([1.,0.,-1.])}}
    rt = Runtime()
    target = .12011450695827758
    result, receipt = calibrate_teacher(rt, 'support', [(1,[2,3],[0,2])], action,
                                         target_kl=target, temperature=1., scales=(.25,.5,1.))
    assert receipt['scale'] == pytest.approx(.5)
    np.testing.assert_array_equal(result['steering'][14], [.5,0.,-.5])
    path=tmp_path/'action.npz'
    result = scale_action(action, .5)
    receipt = save_teacher(path,result,provenance={'source':'fixture'})
    loaded, meta = load_teacher(path)
    assert len(receipt) == 64 and meta['provenance'] == {'source':'fixture'}
    np.testing.assert_array_equal(loaded['steering'][14], result['steering'][14])


def test_psv_uses_only_frozen_support_and_distinct_persistent_members():
    class Runtime:
        def generate(self, panel, assignments, *, temperature, output_control, **kwargs):
            assert panel == 'support'
            assert temperature == 0
            correct = bool(output_control.bias[0] > 0)
            rows=[{'member': slot, 'q': q, 'correct': correct, 'tokens':7} for slot,q in assignments]
            return rows, {}

    choices = fixed_logit_members(17, (100,101,102), sigma=.4)
    assert len(choices) == 3
    assert len({id(value['output_control']) for value in choices.values()}) == 3
    pack, receipt = select_psv(Runtime(), choices, [0,2], k=2, max_tokens=10)
    assert len(pack) == 2 and len(set(receipt['selected_members'])) == 2
    assert receipt['generated_tokens'] == 42
    assert receipt['scores'][0]['accuracy_pct'] >= receipt['scores'][-1]['accuracy_pct']


def test_kl_calibration_weights_questions_equally_and_lo_ra_roundtrips(tmp_path):
    from level5_teachers import measured_teacher_kl
    from output_control_fit import prefix_metrics

    class Runtime:
        def matched_prefixes(self, panel, assignments, **action):
            coordinates=[(q,p) for q,_,positions in assignments for p in positions]
            shift=np.asarray([[1.,0.] if q == 1 else [2.,0.] for q,_ in coordinates])
            return dict(qids=np.array([q for q,_ in coordinates]), positions=np.array([p for _,p in coordinates]),
                        base_logits=np.zeros_like(shift), centered_delta=shift)

    contexts=[(1,[7],[0,1]),(1,[5],[0]),(2,[9],[1])]
    result=measured_teacher_kl(Runtime(),'support',contexts,{},temperature=.6,chunk=1)
    expected=[prefix_metrics(np.zeros((1,2)),np.array([[x,0.]]),np.array([[x,0.]]),
                             temperature=.6)['base_to_deep_kl'] for x in (1.,2.)]
    assert result['base_to_deep_kl'] == pytest.approx(np.mean(expected))
    runtime=SimpleNamespace(model=SimpleNamespace(get_submodule=lambda _:SimpleNamespace(in_features=10,out_features=8)))
    action=lora_library(runtime,layers=(14,),seeds=(11,))['l14_s11_negative']
    path=tmp_path/'lora.npz'
    save_teacher(path,action)
    loaded,_=load_teacher(path)
    original=next(iter(action['lowrank'].values()))
    reconstructed=next(iter(loaded['lowrank'].values()))
    assert original.scale == reconstructed.scale < 0
    np.testing.assert_array_equal(original.down,reconstructed.down)
    np.testing.assert_array_equal(original.up,reconstructed.up)


def test_multilayer_teacher_has_one_rank8_signed_delta_per_projection():
    from level5_teachers import multilayer_lora_library

    runtime=SimpleNamespace(model=SimpleNamespace(get_submodule=lambda _:SimpleNamespace(in_features=13,out_features=11)))
    actions=multilayer_lora_library(runtime,layers=(14,16,20),seeds=(7,),sigma=.001)
    positive=actions['l14-20_s7_positive']['lowrank']
    negative=actions['l14-20_s7_negative']['lowrank']
    assert len(positive)==len(negative)==3
    assert len({tuple(change.down.flatten()) for change in positive.values()})==3
    for name,plus in positive.items():
        minus=negative[name]
        np.testing.assert_array_equal(plus.down,minus.down)
        np.testing.assert_array_equal(plus.up,minus.up)
        assert plus.scale == -minus.scale
        np.testing.assert_allclose(np.sqrt(np.mean((plus.scale * (plus.up @ plus.down))**2)),.001,rtol=1e-6)


def test_logarithmic_strength_expansion_finds_a_measured_kl_bracket(monkeypatch):
    import level5_teachers as teachers

    def measure(_rt,_panel,_prefix,action,**_):
        strength=float(action['steering'][14][0])
        # Weak updates have a real nonmonotonic pre-floor. The first bracket is 16 to 32.
        return {'base_to_deep_kl': {1.:.0002,2.:.0001,4.:.0003,8.:.00015}.get(
            strength,.02 * (strength/23.)**2)}

    monkeypatch.setattr(teachers,'measured_teacher_kl',measure)
    action={'steering':{14:np.array([1.])}}
    scaled, meta=teachers.calibrate_teacher(None,'support',[(0,[7],[0])],action,target_kl=.02,
                                             expand=True,max_scale=64,noise_floor=.00001)
    assert meta['eligible'] and meta['matched']
    assert meta['base_to_deep_kl']==pytest.approx(.02,rel=.25)
    assert 16 < float(scaled['steering'][14][0]) < 32
    assert meta['non_monotone_steps'] >= 1


def test_target_kl_band_does_not_allow_noise_floor_masquerading_as_teacher():
    from level5_teachers import teacher_acceptance

    assert teacher_acceptance(.02,target_kl=.02,noise_floor=.00039)['eligible']
    # Strict inequality: precisely 50x is insufficient.
    assert not teacher_acceptance(.02,target_kl=.02,noise_floor=.0004)['eligible']
    assert not teacher_acceptance(.004,target_kl=.02,noise_floor=0.)['eligible']
    assert teacher_acceptance(.02,target_kl=.02,noise_floor=0.)['eligible']
