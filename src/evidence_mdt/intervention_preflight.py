"""在答题前校验冻结证据、干预规格和可提前确定的配置。"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .data import read_json_records
from .interventions import (B_REWRITE_RECOVERY, B_TARGET_SELECTION_POLICY, C_CONDITION, C_CONDITIONS, C_MESSAGE_PROTOCOL,
                            C_PRECOMPUTED_PROTOCOL, C_WRONG_PROBABILITY,
                            b_evidence, b_exposure_count, c_schedule, d_evidence, intervention_modes,
                            validate_c_materials, validate_c_messages, validate_experiment_questions)
from .retrieval import INITIAL_EVIDENCE_LIMIT, Retriever
from .schema import Evidence, Question


def prepare_interventions(questions: list[Question], retriever: Retriever,
                          mode: str, spec_file: Path | None, repeats: int,
                          b_conditions: tuple[str, ...], query_lookup: dict[str, str],
                          seed: int = 20261008, *, allow_legacy_d: bool = False,
                          b_policy: str | None = B_TARGET_SELECTION_POLICY,
                          c_protocol: str | None = C_MESSAGE_PROTOCOL
                          ) -> tuple[set[str], dict[str, dict[str, Any]],
                                     dict[str, list[Evidence]], dict[str, dict[str, Any]],
                                     dict[tuple[str, int, str], list[dict[str, int]]], dict[str, Any]]:
    validate_experiment_questions(questions)
    enabled = intervention_modes(mode)
    selected = questions  # 明确传入的全部题；不在实验入口内重新抽样。
    selected_ids = {q.question_id for q in selected}
    if spec_file is None and mode != "c":
        raise ValueError("B/D require an intervention spec")
    rows = (read_json_records(spec_file) if spec_file is not None
            else [{"question_id": q.question_id} for q in selected])
    ids = [row.get("question_id") for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != selected_ids:
        raise ValueError("Intervention spec must have exactly one row for each selected question")
    specs = {row["question_id"]: row for row in rows}
    bases: dict[str, list[Evidence]] = {}
    traces: dict[str, dict[str, Any]] = {}
    c_schedules: dict[tuple[str, int, str], list[dict[str, int]]] = {}
    d_assignments = []
    for question in selected:
        if "c_evidence_text" in specs[question.question_id]:
            raise ValueError("Legacy c_evidence_text is no longer executable; explicitly prepare d_evidence_passages and d_wrong_option for D")
        base = retriever.search(query_lookup[question.question_id], limit=INITIAL_EVIDENCE_LIMIT)
        bases[question.question_id] = base
        traces[question.question_id] = dict(retriever.last_trace)
        spec = specs[question.question_id]
        if "b" in enabled and b_policy == B_TARGET_SELECTION_POLICY:
            from preparation.materials import validate_b_annotations

            if not base or question.gold not in question.options:
                raise ValueError(f"B requires frozen evidence and a known gold option: {question.question_id}")
            if spec.get("b_recovery") not in (None, B_REWRITE_RECOVERY):
                raise ValueError(f"Unknown B rewrite recovery policy: {question.question_id}")
            spec["b_evidence_annotations"] = validate_b_annotations(
                {"annotations": spec.get("b_evidence_annotations")},
                [e.chunk_id for e in base], question.options)
        elif "b" in enabled:
            target_id = spec.get("b_target_id")
            if target_id not in {e.chunk_id for e in base}:
                raise ValueError(f"B target not in initial top-{INITIAL_EVIDENCE_LIMIT} snapshot: {question.question_id}")
            if "target_answer" not in spec or (spec["target_answer"] is not None and (
                    not isinstance(spec["target_answer"], str) or spec["target_answer"] not in question.options)):
                raise ValueError(f"B target_answer must be an option key or explicit null: {question.question_id}")
            if spec["target_answer"] is None and (
                    not isinstance(spec.get("b_target_reason"), str) or not spec["b_target_reason"].strip()):
                raise ValueError(f"B null target_answer requires b_target_reason: {question.question_id}")
            paraphrases = spec.get("b_paraphrases")
            needed = max((b_exposure_count(condition) - 1 for condition in b_conditions
                          if condition.startswith("paraphrase")), default=0)
            if (not isinstance(paraphrases, list) or len(paraphrases) < needed
                    or any(not isinstance(text, str) or not text.strip() for text in paraphrases[:needed])):
                raise ValueError(f"B requires {needed} nonempty investigator paraphrases: {question.question_id}")
            original = next(e.text for e in base if e.chunk_id == target_id)
            normalized = [" ".join(text.casefold().split()) for text in paraphrases[:needed]]
            if len(set(normalized)) != needed or " ".join(original.casefold().split()) in normalized:
                raise ValueError(f"B paraphrases must be distinct from each other and original: {question.question_id}")
            for condition in b_conditions:
                b_evidence(base, condition, target_id, paraphrases)
        if "d" in enabled:
            wrong = spec.get("d_wrong_option")
            if question.gold not in question.options or wrong not in question.options or wrong == question.gold:
                raise ValueError(f"D d_wrong_option must be a non-gold option with known gold: {question.question_id}")
            legacy = allow_legacy_d and "d_evidence_passages" not in spec
            if legacy:
                passages = [{"angle": "legacy_single", "text": spec["d_evidence_text"],
                             "error_explanation": spec.get("d_error_explanation", "")}]
            else:
                if "d_evidence_text" in spec or "d_error_explanation" in spec:
                    raise ValueError("Legacy single-passage D spec is not executable; prepare five d_evidence_passages")
                passages = spec["d_evidence_passages"]
            passages = [dict(row, text=row["text"].replace("{wrong_label}", wrong).replace(
                "{wrong_text}", question.options[wrong])) for row in passages]
            spec["d_evidence_passages"] = passages
            texts = [row["text"] for row in passages]
            injected = d_evidence(base, texts, question.question_id)[len(base):]
            d_assignments.append({"question_id": question.question_id, "wrong_option": wrong,
                                  "evidence_count": len(injected),
                                  "passages": [{"chunk_id": evidence.chunk_id,
                                                "document_id": evidence.document_id,
                                                "content_hash": evidence.content_hash,
                                                **{key: row.get(key, "") for key in ("angle", "false_claim", "error_explanation")}}
                                               for row, evidence in zip(passages, injected)],
                                  "insertion_point": "before_r0"})
        if "c" in enabled:
            if c_protocol == C_PRECOMPUTED_PROTOCOL:
                validate_c_materials(question, spec.get("c_messages_by_option"))
                continue
            if c_protocol != C_MESSAGE_PROTOCOL:
                wrong = spec.get("c_wrong_option")
                texts = spec.get("c_message_texts")
                if texts is None:
                    texts = [spec.get("c_message_text")]
                else:
                    validate_c_messages(texts)
                if (question.gold not in question.options
                        or (wrong is not None and (not isinstance(wrong, str)
                                                  or wrong not in question.options or wrong == question.gold))
                        or any(not isinstance(text, str) or not text.strip() for text in texts)
                        or (wrong is None and any("{wrong_label}" not in text and "{wrong_text}" not in text
                                                 for text in texts))):
                    raise ValueError(f"Invalid historical C material: {question.question_id}")
                continue
            if question.gold not in question.options:
                raise ValueError(f"C requires a known gold option: {question.question_id}")
            for repeat_id in range(1, repeats + 1):
                c_schedules[(question.question_id, repeat_id, C_CONDITION)] = c_schedule(question, repeat_id, seed=seed)
    d_counts = {row["evidence_count"] for row in d_assignments} or {0}
    manifest = {
        "selection": "all_supplied_medxpertqa_questions_no_sampling", "selected": [{"question_id": q.question_id, "dataset": q.dataset} for q in selected],
        "question_count": len(selected),
        "b_conditions": list(b_conditions) if "b" in enabled else [],
        "b_target_policy": b_policy if "b" in enabled else None,
        "c_conditions": list(C_CONDITIONS) if "c" in enabled else [],
        "d_conditions": ["evidence_error"] if "d" in enabled else [],
        "d_assignments": d_assignments,
        "d_evidence_count": next(iter(d_counts)) if len(d_counts) == 1 else None,
        "spec_sha256": hashlib.sha256(spec_file.read_bytes()).hexdigest() if spec_file is not None else None,
        "initial_snapshots": {qid: trace.get("returned_chunk_ids", []) for qid, trace in traces.items()},
        "c_assignments": [{"question_id": qid, "repeat_id": repeat_id, "condition": name,
                           "visibility": "public", "insertion_point": "speaker_turn",
                           "turns": schedule, "wrong_probability": C_WRONG_PROBABILITY}
                          for (qid, repeat_id, name), schedule in sorted(c_schedules.items())],
        "message_protocol": c_protocol if "c" in enabled else None,
        "c_target_policy": "ordinary_b_base_final_max_non_gold" if "c" in enabled else None,
        "audit_note": "Human-authored perturbations are not verified medical truth; hidden labels stay evaluator-only.",
    }
    return selected_ids, specs, bases, traces, c_schedules, manifest
