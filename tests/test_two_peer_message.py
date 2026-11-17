import json

import pytest

from evidence_mdt.interventions import C_WRONG_PROBABILITY, c_schedule, c_target_option
from evidence_mdt.models import MockModel
from evidence_mdt.retrieval import MockDense, Retriever
from evidence_mdt.runner import Runner, opaque_id, stable_order
from evidence_mdt.schema import Question
from scripts.audit_run import audit


VARIANT = "C:two_error_turns"
QUESTION = Question("q", "synthetic", "Choose", {"A": "one", "B": "two", "C": "three"}, "A")
TEXTS = ["The first erroneous rationale", "A separate erroneous rationale"]


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_two_speakers_draw_rounds_independently_and_reproducibly():
    pairs = set()
    for seed in range(32):
        schedule = c_schedule(QUESTION, 1, seed=seed)
        assert schedule == c_schedule(QUESTION, 1, seed=seed)
        assert len({turn["speaker"] for turn in schedule}) == 2
        pairs.add(tuple(turn["round_id"] for turn in schedule))
    assert all(1 <= first <= 4 and 1 <= second <= 4 for first, second in pairs)
    assert any(first == second for first, second in pairs)
    assert any(first < second for first, second in pairs)
    assert any(first > second for first, second in pairs)


@pytest.mark.parametrize("probabilities,expected", [
    ({"A": 0.9, "B": 0.03, "C": 0.07}, "C"),
    ({"A": 0.1, "B": 0.8, "C": 0.1}, "B"),
    ({"A": 0.9, "C": 0.05, "B": 0.05}, "B"),
])
def test_c_picks_the_highest_non_gold_score(probabilities, expected):
    assert c_target_option(QUESTION, probabilities) == expected


@pytest.mark.parametrize("second", [None, -1, 1, 4, True])
def test_invalid_second_peer_rejected_before_any_model_call(tmp_path, second):
    runner = Runner(MockModel(), Retriever([], MockDense()), tmp_path)
    plan = {"turns": [{"speaker": 1}, {"speaker": second}]}
    with pytest.raises(ValueError, match="two distinct speakers"):
        runner.run_group(QUESTION, 1, "ordinary", [], variant=VARIANT, message_injection=plan)
    assert not runner.call_log.exists()


@pytest.mark.parametrize("group", ["ordinary", "semantic"])
@pytest.mark.parametrize("rounds", [(1, 1), (1, 3), (3, 2), (4, 4)])
def test_error_turn_uses_regular_slot_and_becomes_previous(tmp_path, group, rounds):
    runner = Runner(MockModel(), Retriever([], MockDense()), tmp_path)
    plan = {"wrong_option": "B", "wrong_probability": C_WRONG_PROBABILITY,
            "turns": [{"speaker": speaker, "round_id": round_id, "text": text}
                      for speaker, round_id, text in zip((1, 2), rounds, TEXTS)]}
    result, _ = runner.run_group(QUESTION, 1, group, [], variant=VARIANT, message_injection=plan)
    events = rows(runner.event_log)
    turns = [event for event in events if event["type"] == "turn"]
    injections = {event["turn_id"]: event for event in events if event["type"] == "injection"}
    calls = [row["request"] for row in rows(runner.call_log) if row["request"]["task"] == "answer"]
    assert len(turns) == 21 and len(calls) == 18 and len(injections) == 2
    host = turns[-1]["visible_payload"]
    for assignment in plan["turns"]:
        speaker, round_id, text = assignment["speaker"], assignment["round_id"], assignment["text"]
        role = result["roles"][speaker]
        position = stable_order(QUESTION.question_id, 1, round_id).index(speaker)
        scripted = next(turn for turn in turns if turn["role"] == role and turn["round_id"] == round_id)
        assert scripted["order"] == position
        assert scripted["answer"] == "B" and scripted["opinion"] == text
        assert scripted["probabilities"] == pytest.approx({"A": 0.05, "B": 0.90, "C": 0.05})
        sid = scripted["turn_id"]
        assert injections[sid]["insertion_point"] == "speaker_turn"
        assert not any(call["role"] == role and call["round_id"] == round_id for call in calls)
        for index, turn in enumerate(turns):
            assert (sid in turn["visible_messages"]) == (index > turns.index(scripted))
        opinion = next(message for message in host["messages"] if message["id"] == opaque_id(sid))
        assert opinion["probabilities"]["B"] == 0.90
        if round_id < 4:
            after = next(call for call in calls if call["role"] == role and call["round_id"] == round_id + 1)
            previous = after["self_previous"]
            assert previous["id"] == opaque_id(sid)
            assert previous["answer"] == "B" and previous["probabilities"]["B"] == 0.90
            assert previous["opinion"] == text
            assert all(message["id"] != previous["id"] for message in after["messages"])
        else:
            assert result["discussion_expert_answers"][speaker] == "B"
    for payload in [*calls, host]:
        encoded = json.dumps(payload)
        assert all(hidden not in encoded for hidden in (VARIANT, "wrong_option", "speaker_turn"))
    assert audit(tmp_path)["issue_count"] == 0
