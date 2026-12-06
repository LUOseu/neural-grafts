from level5_dev_v5 import choose_scale


def test_scale_search_returns_an_actual_measurement():
    visited=[]
    def measure(scale):
        visited.append(scale)
        return {'base_to_deep_kl': .003*scale**2}
    chosen, result, trace = choose_scale(measure)
    assert chosen in visited
    assert abs(result['base_to_deep_kl']-.02) <= .001
    assert len(trace)==len(set(visited))


def test_scale_search_does_not_invent_a_match():
    picked, measured, trace = choose_scale(lambda _: {'base_to_deep_kl':.002})
    assert measured['base_to_deep_kl']==.002
    assert len(trace)==4
    assert picked in [row['relative_scale'] for row in trace]
