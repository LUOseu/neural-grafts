from types import SimpleNamespace

from profile_dense_runtime import profile_calls


def test_profile_tracks_rpc_and_decode_and_restores_original_methods():
    gen = lambda: 1
    rpc = lambda _method: 2
    runtime = SimpleNamespace(engine=SimpleNamespace(generate=gen), rpc=rpc)
    ticks = iter((0, 1, 2, 5, 6, 10))
    with profile_calls(runtime, clock=lambda: next(ticks)) as profile:
        runtime.rpc('perturb_self_weights')
        assert runtime.engine.generate() == 1
        runtime.rpc('ts_restore_base')
    assert profile['seconds'] == {'perturb_rpc': 1, 'engine_generate': 3, 'restore_rpc': 4}
    assert runtime.engine.generate is gen and runtime.rpc is rpc
