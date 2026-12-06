import pytest

from formal_discovery import atomic_json, digest
from level5_locked_native import ballot_grid, verify_frozen_paths, replay_bank


def test_freeze_rejects_unapproved_manifest_before_opening_it(tmp_path):
    freeze=tmp_path/'freeze.json'
    manifest=tmp_path/'manifest.json'
    atomic_json(manifest, {'opaque': 'test source', 'provenance': {}})
    atomic_json(freeze, {'locked_manifest_sha256': 'x', 'contracts': {'track1': {}}, 'artifact_sha256': {}})
    with pytest.raises(ValueError, match='locked manifest checksum'):
        verify_frozen_paths(freeze, digest(freeze), manifest)
    with pytest.raises(ValueError, match='freeze checksum'):
        verify_frozen_paths(freeze, 'wrong', manifest)


def test_K20_prefix_replay_preserves_fixed_chronology_and_scopes():
    tickets=[{'q':0,'slot':i,'answer':a,'correct':a=='win','tokens':i+1,'token_ids':[i]*(i+1)}
             for i,a in enumerate(['win','lose','win','lose'])]
    grid=ballot_grid(tickets,1,4)
    result=replay_bank(grid, [(0,i,1.) for i in range(4)], {'beta':.25, 'support_mean':1., 'support_std':2.}, [1,4])
    assert result['k4']['normalized_uniform']['winner']==['win']
    assert result['k4']['normalized_certainty']['exact_flips']==0
    assert result['k4']['normalized_certainty']['replay_tokens']<=sum(range(1,5))
    assert result['k4']['measured_online_gpu_h'] is None
    with pytest.raises(ValueError, match='duplicate'):
        ballot_grid(tickets+[tickets[0]],1,4)


def test_missing_preanswer_feature_is_exactly_neutral_under_signed_weights():
    tickets=[{'q':0,'slot':i,'answer':a,'correct':a=='right','tokens':1,'token_ids':[i]}
             for i,a in enumerate(['right','wrong','right','other'])]
    bank=ballot_grid(tickets,1,4)
    cal={'beta':.25,'support_mean':20.,'support_std':2.}
    missing=[(0,0,None),(0,1,19.),(0,2,20.),(0,3,22.)]
    explicit=missing.copy()
    explicit[0]=(0,0,20.)
    assert replay_bank(bank,missing,cal,[4])==replay_bank(bank,explicit,cal,[4])
