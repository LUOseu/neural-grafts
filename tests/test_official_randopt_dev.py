import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from official_randopt_dev import guarded_engine


def test_capture_is_observational_and_ignores_non_scoring_phases(tmp_path):
    from official_randopt_dev import register_capture

    completion = SimpleNamespace(text="the same answer", token_ids=(2, 5), finish_reason="stop")
    prompt_output = [SimpleNamespace(outputs=[completion])]
    ray = SimpleNamespace(get=lambda result: result)
    author = SimpleNamespace(ray=ray)

    def native_base():
        return author.ray.get(prompt_output)

    def native_ensemble():
        author.ray.get([None])
        return author.ray.get([prompt_output, prompt_output])

    author.evaluate_base_model = native_base
    author.run_ensemble_evaluation = native_ensemble
    path = tmp_path / "raw.jsonl"
    with register_capture(author, path):
        assert author.ray.get(prompt_output) is prompt_output
        assert author.evaluate_base_model() is prompt_output
        assert author.run_ensemble_evaluation()[0] is prompt_output
    assert author.ray is ray
    assert author.evaluate_base_model is native_base
    receipts = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["phase"], row["batch_index"], row["generated_tokens"]) for row in receipts] == [
        ("evaluate_base_model", 0, 2), ("run_ensemble_evaluation", 0, 2), ("run_ensemble_evaluation", 1, 2)
    ]


def test_native_engine_cannot_start_on_a_different_ray_card():
    calls = []
    ray = SimpleNamespace(cluster_resources=lambda: {"GPU": 1})

    def native_launch(num_engines, model_name, precision="bfloat16", tensor_parallel_size=1,
                      gpu_memory_utilization=.75):
        calls.append((num_engines, model_name, precision, tensor_parallel_size, gpu_memory_utilization))

    safe = guarded_engine(native_launch, ray, "3", .55, probe=lambda: (["2"], "2"))
    with pytest.raises(RuntimeError, match="Ray"):
        safe(1, "/path/to/Qwen", precision="bfloat16", tensor_parallel_size=1)
    assert not calls
    safe = guarded_engine(native_launch, ray, "3", .55, probe=lambda: (["3"], "3"))
    safe(1, "/path/to/Qwen", precision="bfloat16", tensor_parallel_size=1)
    assert calls == [(1, "/path/to/Qwen", "bfloat16", 1, .55)]
    with pytest.raises(RuntimeError, match="one GPU"):
        safe(1, "/path/to/Qwen", "bfloat16", 2)
    assert len(calls) == 1
