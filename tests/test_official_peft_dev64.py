from pathlib import Path

import pytest

from formal_discovery import atomic_json, digest
from official_peft_dev64 import shared_stage


def build(root):
    root.mkdir()
    ids=['a','b']
    dev=[{'source_row_id':key} for key in ids]
    receipts=root/'receipts'
    receipts.mkdir()
    rows=[{'member':slot,'q':q,'tokens':1} for slot in range(4) for q in range(2)]
    atomic_json(receipts/'p.json',{'requests':[[r['member'],r['q'],2048] for r in rows],'rows':rows})
    atomic_json(root/'contract.json',{'manifest_sha256':'dev'})
    atomic_json(root/'summary.json',{'status':'COMPLETE','manifest_sha256':'dev','panel':'dev','stage':'shared','seed':991823,
        'source_row_ids':ids,'slots':4,'per_ticket_cap':2048,'offers':8,'generated_tokens':8,
        'contract_sha256':digest(root/'contract.json'),'receipt_sha256':{'p.json':digest(receipts/'p.json')}})
    return dev


def test_uses_exact_complete_shared_coordinates(tmp_path):
    root=tmp_path/'bank'
    dev=build(root)
    out=shared_stage(root,dev,'dev')
    assert [[r['member'] for r in bank] for bank in out['questions']]==[[0,1,2,3],[0,1,2,3]]


def test_shared_archive_rejects_modified_receipt(tmp_path):
    root=tmp_path/'bank'
    dev=build(root)
    (root/'receipts/p.json').write_text('tamper')
    with pytest.raises(ValueError,match='changed'):
        shared_stage(root,dev,'dev')
