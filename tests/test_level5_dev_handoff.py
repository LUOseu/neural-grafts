import numpy as np

from level5_dev_handoff import idle_uuid, paired_audit
from queue_level5_turn24 import pci_index


def test_gpu_inventory_needs_low_memory_and_no_compute_process():
    gpus = '0, GPU-a, 1, 0\n1, GPU-b, 1, 0\n2, GPU-c, 540, 0\n3, GPU-d, 8, 3'
    assert idle_uuid(gpus, 'GPU-b', [3, 2, 1, 0]) == ['GPU-a']
    assert idle_uuid(gpus, 'GPU-b', [1, 2]) == []


def test_numeric_visibility_matches_nvml_and_pci_enumeration():
    gpus = '0, GPU-a, 00000000:23:00.0\n1, GPU-b, 00000000:A1:00.0'
    assert pci_index(gpus, 'GPU-b') == '1'
    import pytest
    with pytest.raises(ValueError, match='PCI'):
        pci_index(gpus.replace('23:00.0', 'C1:00.0'), 'GPU-b')


def test_paired_audit_uses_same_teacher_flips_and_question_resampling():
    uniform = [(0.05, 3, 1), (0.02, 1, 0)]
    weighted = [(0.04, 3, 2), (0.01, 1, 1)]
    result = paired_audit(uniform, weighted, draws=100)
    assert np.isclose(result['deep_to_controller_kl_delta'], -0.01)
    assert result['flip_recovery_delta'] == 0.5
    assert result['teacher_flips'] == 4
