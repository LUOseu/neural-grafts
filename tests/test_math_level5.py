import pytest

from math_pilot import validate_manifest


def test_extra_panel_is_strictly_l5_and_only_support():
    rows = [{'source_row_id':f'x:{i}', 'level':5, 'ground_truth':'1', 'messages':[{'role':'user','content':'x'}]}
            for i in range(80)]
    assert validate_manifest({'support':rows}, 'support-extra')==rows
    with pytest.raises(ValueError,match='unique'):
        validate_manifest({'support':rows[:-1]+[rows[0]|{'level':4}]}, 'support-extra')
    with pytest.raises(ValueError,match='support-only'):
        validate_manifest({'support':rows,'test':[]}, 'support-extra')


def test_merge_preserves_old_hidden_values_and_reindexes_questions(tmp_path):
    from types import SimpleNamespace
    import numpy as np

    from contrastive_campaign import save_npz
    from formal_discovery import atomic_json, digest, read_json
    from math_level5_support_merge import run

    def question(i, level=5):
        return {'source_row_id': f'x:{i}', 'level': level, 'ground_truth': '1',
                'messages': [{'role': 'user', 'content': str(i)}]}

    original = [question(i, 5 if i % 3 == 0 else 4) for i in range(120)]
    extra = [question(i) for i in range(120, 200)]
    retained = original[::3]+extra

    def bank(name, panel, items, stream):
        root, manifest = tmp_path/name, tmp_path/f'{name}.json'
        atomic_json(manifest, {'support':items, 'provenance':{'parent_formal_split_sha256':'frozen'}})
        model = {key: 'same' for key in ('model_config_sha256','context_max_position_embeddings','temperature',
                                         'top_p','max_new_tokens','replay_prefix_tokens','seed','sites','feature_markers')}
        contract=root/'contract.json'
        atomic_json(contract, model|{'panel':panel,'questions':len(items),'draws':8,'stream':stream,
                                    'split_sha256':digest(manifest), 'code_sha256':dict.fromkeys(
                                       ('contrastive_runtime.py','math_pilot_data.py','legacy_math_judge'),'aaa')})
        fname=root/'features/000000.npz'
        values = [10*int(q['source_row_id'].split(':')[1])+k for k in range(8) for q in items]
        save_npz(fname,{'proof':np.asarray(values,dtype=np.float16).reshape(-1,1)})
        bname=root/'ballots/000000.json'
        atomic_json(bname,{'rows':[{'member':k,'q':q,'outcomes':{'2048':{'normalized_kind':'value'}}}
                                   for k in range(8) for q in range(len(items))],
                           'features_sha256':digest(fname)})
        atomic_json(root/'summary.json',{'status':'COMPLETE','contract_sha256':digest(contract),
            'covered_file_hashes':{'000000':{'features_sha256':digest(fname),'ballots_sha256':digest(bname)}}})
        return root, manifest

    original_folder, original_manifest = bank('original','support',original,593)
    extra_folder, extra_manifest = bank('extra','support-extra',extra,594)
    merged = tmp_path/'merged.json'
    atomic_json(merged, {'support':retained, 'provenance':{'parent_formal_split_sha256':'frozen'}})
    out=tmp_path/'merged'
    run(SimpleNamespace(original=original_folder, original_manifest=original_manifest, extra=extra_folder,
                        extra_manifest=extra_manifest, manifest=merged, out=out))
    with np.load(out/'features/000000.npz') as data:
        np.testing.assert_array_equal(data['proof'].ravel(), np.arange(16)*30)
    summary=read_json(out/'summary.json')
    assert summary['reused_ballots']==320 and summary['extra_ballots']==640
    assert summary['new_merge_generation_s']==0.
