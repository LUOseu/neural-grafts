
import pytest

from formal_discovery import mistral_head_override
from phase23_focus import is_memory_collision


def test_mistral_head_override_is_model_and_shape_scoped():
    assert mistral_head_override({'model_type':'mistral','hidden_size':4096,'num_attention_heads':32}) == {'head_dim':128}
    assert mistral_head_override({'model_type':'mistral','hidden_size':4096,'num_attention_heads':32,'head_dim':None}) == {'head_dim':128}
    assert mistral_head_override({'model_type':'mistral','hidden_size':4096,'num_attention_heads':32,'head_dim':64}) == {}
    assert mistral_head_override({'model_type':'qwen2','hidden_size':3584,'num_attention_heads':28}) == {}
    with pytest.raises(ValueError, match='head_dim'):
        mistral_head_override({'model_type':'mistral','hidden_size':4095,'num_attention_heads':32})


def test_retry_recognizes_runtime_oom_and_preserves_cpu_errors(tmp_path):
    log=tmp_path/'log'
    log.write_text('old torch.OutOfMemoryError\n')
    offset=log.stat().st_size
    with log.open('a') as file:
        file.write("TypeError: unsupported operand type(s) for *: 'int' and 'NoneType'\n")
    assert not is_memory_collision(log, offset)
    with log.open('a') as file:
        file.write('CUDA out of memory.\n')
    assert is_memory_collision(log, offset)


def test_anchor_retries_current_memory_failure_without_repeating_previous_command(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import phase23_focus as focus

    args = SimpleNamespace(results=tmp_path, poll=0)
    records, statuses, launches = {}, [], []

    def fake_run(args, **kwargs):
        status = 1 if not launches else 0
        launches.append(args)
        if status:
            kwargs['stdout'].write('torch.OutOfMemoryError from simultaneous memory allocation\n')
        return SimpleNamespace(returncode=status)

    monkeypatch.setattr(focus, 'wait_for_gpu', lambda args: None)
    monkeypatch.setattr(focus.subprocess, 'run', fake_run)
    result = focus.run_step(args, 'gsm_base', ['formal_serving.py', 'run'], tmp_path/'base_focus.json',
                            records, lambda stage, name: statuses.append((stage, name)))
    assert result.returncode == 0 and launches[0] == launches[1]
    assert records['gsm_base']['memory_retries'] == 1
    assert records['gsm_base']['step_attempt'] == 2
    assert statuses.count(('RUNNING', 'gsm_base')) == 2
