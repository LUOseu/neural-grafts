import json

import pytest

from official_baseline_inputs import export_randopt, validate_mixed_pairs


def make_panel(panel, offset, count):
    return {panel: [{"source_row_id":str(i+offset),"level":5,"subject":"algebra",
                    "problem":f"problem {i+offset}","ground_truth":"1",
                    "messages":[{"role":"user","content":f"problem {i+offset}"}]}
                   for i in range(count)],
            "provenance":{"parent_formal_split_sha256":"frozen"}}


def test_randopt_export_accepts_only_disjoint_l5_and_author_schema(tmp_path):
    support,dev=make_panel("support",0,120),make_panel("dev",120,64)
    paths=export_randopt(support,dev,tmp_path)
    assert len(paths["train"].read_text().splitlines())==120
    assert json.loads(paths["dev"].read_text().splitlines()[0])=={
        "problem":"problem 120","answer":"1","level":5,"subject":"algebra",
    }
    with pytest.raises(ValueError,match="isolated"):
        export_randopt(support | {"test":[]},dev,tmp_path)
    with pytest.raises(ValueError,match="overlap"):
        export_randopt(support,make_panel("dev",100,64),tmp_path)


def test_caa_selects_first_resolved_positive_negative_per_question():
    examples=make_panel("support",0,120)["support"]
    ballots=[]
    for q,member,ok,kind in ((0,3,False,"value"),(0,1,False,"value"),(0,2,True,"value"),
                             (1,0,True,"value"),(1,1,False,"lexical_fallback")):
        ballots.append({"q":q,"member":member,"text":f"trace{q}/{member}",
                        "outcomes":{"2048":{"normalized_correct":ok,"normalized_kind":kind,
                                           "gold_kind":"value"}}})
    pair,=validate_mixed_pairs(examples,ballots)
    assert pair["members"]==[2,1]
    assert pair["answer_matching_behavior"]=="trace0/2"
