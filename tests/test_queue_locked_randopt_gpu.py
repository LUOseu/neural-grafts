from queue_math_l5_locked_official_a6000 import randopt_candidates


def test_randopt_requires_requested_free_memory_and_no_external_process():
    inventory = """0, GPU-zero, 47923, 0
1, GPU-one, 48500, 0
2, GPU-two, 47924, 0
3, GPU-three, 48500, 0
"""
    compute = 'GPU-one\n'
    pmon = """# gpu pid type sm mem enc dec jpg ofa command
       0    -  -    -   -   -   -   -   -   -
       1  101  C    0   0   -   -   -   -   python
       2    5  G    0   0   -   -   -   -   Xorg
       3  103  G    0   0   -   -   -   -   external
"""
    assert randopt_candidates(inventory, compute, pmon, [3, 2, 1, 0]) == ['GPU-two']
    pmon = pmon.replace('103  G    0   0   -   -   -   -   external', '-  -    -   -   -   -   -   -   -')
    assert randopt_candidates(inventory, compute, pmon, [3, 2, 1, 0]) == ['GPU-three', 'GPU-two']
