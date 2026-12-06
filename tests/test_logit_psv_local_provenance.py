from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from official_logit_psv_dev import checkpoint_provenance


def test_local_checkpoint_uses_author_versions_without_a_false_hub_revision(tmp_path):
    model = tmp_path / "Qwen2.5-7B-Instruct"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen2"}')

    def original(repo_id):
        assert "/home/" not in repo_id and not repo_id.startswith("/")
        return {"versions": {"vllm": "0.19.0"}, "model_revision": "hub-revision", "git_commit": "pinned"}

    local = checkpoint_provenance(original, str(model))
    assert local["versions"] == {"vllm": "0.19.0"}
    assert local["git_commit"] == "pinned"
    assert local["model_revision"] is None
    assert len(local["local_config_sha256"]) == 64
    assert checkpoint_provenance(original, "Qwen/Qwen2.5-7B-Instruct")["model_revision"] == "hub-revision"
