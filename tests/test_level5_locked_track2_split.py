from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from level5_locked_track2_split import admit_while_overlap, formal_reserves_gpu0, terminal_progress


def test_active_formal_queue_reserves_gpu0_even_between_processes():
    assert formal_reserves_gpu0(True,{'stage':'WAITING_FOR_GPU','current':'llama_countdown_seed2861/serving'})
    assert formal_reserves_gpu0(True,{'stage':'RUNNING','current':'llama_countdown_seed2861/discovery'})
    assert not formal_reserves_gpu0(False,{'stage':'COMPLETE'})


def test_fork_only_before_last_lora_arm_and_before_any_residual_receipt():
    assert admit_while_overlap({'stage':'suffix','arm':'base'},False)
    assert admit_while_overlap({'stage':'suffix','arm':'peft12'},False)
    assert admit_while_overlap({'stage':'suffix','arm':'lora_rank0'},False)
    assert not admit_while_overlap({'stage':'suffix','arm':'lora_rank8'},False)
    assert not admit_while_overlap({'stage':'suffix','arm':'base'},True)
    assert not admit_while_overlap({'stage':'suffix','arm':'residual_plus'},False)
    assert terminal_progress({'stage':'suffix','arm':'lora_rank8'},False)
