import json

import pytest

from proposition.data.knowledge_base import load_proposition_kb
from scripts.mimic9.convert_kb import convert


def test_mimic_kb_expands_shared_propositions_and_checks_order(tmp_path):
    path = tmp_path / "kb.json"
    path.write_text(json.dumps({
        "classes": ["a", "b"],
        "propositions": [
            {"id": "p1", "text": "shared finding", "category": "pleura", "role": "shared", "classes": ["a", "b"], "source_ids": ["S1"]},
            {"id": "p2", "text": "other finding", "category": "aorta", "role": "characteristic", "classes": ["b"], "source_ids": ["S1"]},
        ],
    }), encoding="utf-8")
    excerpts = tmp_path / "excerpts.csv"
    excerpts.write_text("id,source_excerpt\np1,shared excerpt\np2,other excerpt\n", encoding="utf-8")
    sources = tmp_path / "sources.md"
    sources.write_text("- S1: Reference one\n", encoding="utf-8")
    output = tmp_path / "p1.json"
    result = convert(path, excerpts, output, sources)
    assert [d["disease_id"] for d in result] == ["a", "b"]
    assert [[p["proposition_id"] for p in d["propositions"]] for d in result] == [["a_p1"], ["b_p1", "b_p2"]]
    assert json.loads(output.read_text(encoding="utf-8")) == result
    kb = load_proposition_kb(output, ["a", "b"])
    assert kb.prop_disease.tolist() == [0, 1, 1]
    assert kb.prop_polarity.tolist() == [1, 1, 1]
    assert len(kb.unique_texts) == 2
    with pytest.raises(ValueError, match="order"):
        load_proposition_kb(output, ["b", "a"])
