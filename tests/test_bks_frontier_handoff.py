import pytest

from bks_frontier_handoff import audit_probe_summary, gpu_idle_index, verify_visible_uuid


def test_handoff_uses_numeric_index_for_idle_uuid_in_pci_order():
    inventory = '1, GPU-target, 00000000:B1:00.0, 1, 0\n0, GPU-elsewhere, 00000000:31:00.0, 21000, 99\n'
    assert gpu_idle_index(inventory, 'GPU-elsewhere, 99\n', 'GPU-target') == 1
    assert gpu_idle_index(inventory, 'GPU-target, 123\n', 'GPU-target') is None
    assert gpu_idle_index(inventory.replace('1, 0', '300, 20'), '', 'GPU-target') is None
    with pytest.raises(ValueError, match='GPU-target'):
        gpu_idle_index(inventory.splitlines()[1], '', 'GPU-target')
    with pytest.raises(ValueError, match='PCI'):
        gpu_idle_index(inventory.replace(':B1:', ':01:'), '', 'GPU-target')


def test_serving_child_checks_torch_uuid_before_loading_checkpoint():
    from types import SimpleNamespace

    class StubCuda:
        def device_count(self):
            return 1

        def get_device_properties(self, ordinal):
            assert ordinal == 0
            return SimpleNamespace(uuid='GPU-ABCD')

    assert verify_visible_uuid(StubCuda(), 'GPU-abcd') == 'GPU-ABCD'
    with pytest.raises(ValueError, match='UUID'):
        verify_visible_uuid(StubCuda(), 'GPU-different')


def test_final_probe_summary_rejects_partial_or_inconsistent_rows():
    uniform = {'accuracy_pct': 50.0, 'coverage_pct': 100.0, 'aggregation_loss_pp': 50.0,
               'wins': [True, False], 'coverage': [True, True], 'zero_flips': 0}
    hidden = uniform | {'wins': [True, True], 'accuracy_pct': 100.0, 'aggregation_loss_pp': 0.0}
    verifier = hidden.copy()
    verifier.pop('zero_flips')
    arms = {'uniform': uniform, 'hidden': hidden, 'length_logprob': uniform,
            'simple_confidence': uniform, 'prompt_verifier_first': verifier}
    full = {'status': 'COMPLETE', 'test_arms': {'20': arms, '50': arms}}
    assert audit_probe_summary(full, 2)['hidden']['accuracy_pct'] == 100.0
    with pytest.raises(ValueError, match='complete K20/K50'):
        audit_probe_summary(full | {'status': 'K20_COMPLETE'}, 2)
    corrupted = full | {'test_arms': {'20': arms, '50': arms | {'hidden': hidden | {'accuracy_pct': 50.0}}}}
    with pytest.raises(ValueError, match='hidden.*accuracy_pct'):
        audit_probe_summary(corrupted, 2)
