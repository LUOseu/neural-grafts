from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from turn38_depth_scale import scale_choice


def test_calibration_prefers_the_least_change_into_target_and_obeys_ceiling():
    results = {0.5:0.001,1.:.003,1.5:.011,2.:.031}
    assert scale_choice(results)==1.5
    assert scale_choice({.5:.001,1.:.002,1.5:.004,2.:.051})==1.5
    assert scale_choice({.5:.053,1.:.081,1.5:.1,2.:.4}) is None
    assert scale_choice({.5:.001,1.:.007,1.5:.012,2.:.031})==1.
    assert scale_choice({.5:.001,1.:.007,1.5:.012,2.:.031},pilot=True)==1.5
