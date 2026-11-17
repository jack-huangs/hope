"""离线检验 B 的冻结证据标注和基线选靶。"""
from copy import deepcopy
import random

import pytest

from evidence_mdt.interventions import b_baseline_selection
from evidence_mdt.schema import Evidence, Question
from preparation.materials import prepare_material


def fixture():
    question = Question("selection-fixture", "MedXpertQA", "Choose an option.",
                        {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"}, "A")
    evidence = [Evidence(f"e{i}", f"d{i}", f"Original passage {i}.") for i in range(10)]
    return question, evidence


def annotations(base, supported):
    return [{"chunk_id": e.chunk_id, "target_answer": supported.get(e.chunk_id),
             "reason": f"Support assessment for {e.chunk_id}."} for e in base]


def generator(rows, calls):
    def call(stage, instruction, data):
        calls.append((stage, instruction, data))
        assert stage == "b_annotation"
        return {"annotations": deepcopy(rows)}
    return call


def test_b_preparation_only_annotates_and_ignores_model_order():
    question, base = fixture()
    rows = annotations(base, {"e1": "A", "e8": "B"})
    calls = []
    spec = prepare_material(question, base, "b", 123, generator(list(reversed(rows)), calls))
    assert spec == {"question_id": question.question_id, "b_evidence_annotations": rows}
    assert [c[0] for c in calls] == ["b_annotation"]
    assert calls[0][2]["question"] == question.public()
    assert "gold" not in calls[0][2]["question"]
    assert [e["chunk_id"] for e in calls[0][2]["evidence"]] == [e.chunk_id for e in base]


def test_b_samples_only_passages_supporting_the_highest_scoring_supported_wrong_option():
    question, base = fixture()
    rows = annotations(base, {"e0": "A", "e1": "B", "e5": "C", "e8": "B"})
    probabilities = {"A": .5, "B": .15, "C": .1, "D": .25}
    seen = set()
    for seed in range(40):
        spec = b_baseline_selection(question, rows, probabilities, seed, 1)
        expected = random.Random(f"{seed}:{question.question_id}:1:B").choice(["e1", "e8"])
        assert spec["b_target_id"] == expected
        assert spec["b_target_candidate_ids"] == ["e1", "e8"]
        assert spec["target_answer"] == "B"
        assert spec["b_target_selection"] == "highest_baseline_non_gold"
        seen.add(expected)
    assert seen == {"e1", "e8"}


@pytest.mark.parametrize("labels", [{}, {"e0": "A"}, {f"e{i}": "A" for i in range(10)}])
def test_b_no_supported_wrong_option_falls_back_to_all_frozen_evidence(labels):
    question, base = fixture()
    rows = annotations(base, labels)
    for seed in range(20):
        spec = b_baseline_selection(question, rows, {"A": .1, "B": .7, "C": .1, "D": .1}, seed, 1)
        pool = [e.chunk_id for e in base]
        expected = random.Random(f"{seed}:{question.question_id}:1:B").choice(pool)
        assert spec["b_target_id"] == expected
        assert spec["b_target_candidate_ids"] == pool
        assert spec["b_target_selection"] == ("no_non_gold_support_fallback" if labels else "all_null_fallback")
        assert spec["target_answer"] == labels.get(expected)
        assert spec["b_target_reason"] == f"Support assessment for {expected}."


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "unknown", "option", "absent", "reason"])
def test_invalid_annotations_never_select_or_generate_paraphrases(corruption):
    question, base = fixture()
    rows = annotations(base, {"e1": "A"})
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows[-1] = deepcopy(rows[0])
    elif corruption == "unknown":
        rows[-1]["chunk_id"] = "outside-frozen-snapshot"
    elif corruption == "option":
        rows[-1]["target_answer"] = "Z"
    elif corruption == "absent":
        rows[-1].pop("target_answer")
    else:
        rows[-1]["reason"] = " "
    calls, saved = [], []
    with pytest.raises(ValueError):
        prepare_material(question, base, "b", 123, generator(rows, calls),
                         checkpoint=lambda spec: saved.append(deepcopy(spec)))
    assert [c[0] for c in calls] == ["b_annotation"]
    assert not saved


def test_annotation_checkpoint_can_be_reused_without_a_model_call():
    question, base = fixture()
    rows = annotations(base, {"e1": "B", "e8": "A"})
    calls, saved = [], []
    prepare_material(question, base, "b", 123, generator(rows, calls), checkpoint=saved.append)
    calls.clear()
    spec = prepare_material(question, base, "b", 123, generator([], calls), previous=saved[0])
    assert spec == saved[0]
    assert not calls


def test_b_equal_wrong_probabilities_use_option_key_order():
    question, base = fixture()
    rows = annotations(base, {"e0": "C", "e9": "B"})
    spec = b_baseline_selection(question, rows, {"A": .5, "B": .2, "C": .2, "D": .1}, 123, 1)
    assert spec["b_target_id"] == "e9" and spec["target_answer"] == "B"
