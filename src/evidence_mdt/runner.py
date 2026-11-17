from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .interventions import (B_CONDITIONS, C_CONDITION, C_WRONG_PROBABILITY, b_evidence,
                            c_target_option, validate_c_messages)
from .models import Model, ModelResponseError, ModelResult
from .retrieval import Retriever
from .prompts import B_PARAPHRASE, C_MATERIAL, PROMPT_VERSION
from .schema import (AgentTurn, Budget, Claim, DependencyEdge, Evidence, Question,
                     claim_text, validate_answer)


GROUPS = ("ordinary", "semantic", "semantic_retrieval")
ROLES = ("diagnostic specialist", "clinical epidemiologist", "pharmacology specialist", "general medicine specialist")


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")


def stable_order(question_id: str, repeat_id: int, round_id: int) -> list[int]:
    key = f"{question_id}:{repeat_id}:{round_id}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    order = list(range(4))
    random.Random(seed).shuffle(order)
    return order


def opaque_id(value: str) -> str:
    """模型只见不含实验组与干预名称的稳定引用 ID。"""
    return "ref:" + hashlib.sha256(value.encode()).hexdigest()[:20]


def target_pubmed_ids(question: Question, evidence: list[Evidence]) -> set[str]:
    """排除题目对应研究的 PMID 摘要及同一文献的其他片段。"""
    if not question.dataset.lower().startswith("pubmedqa"):
        return set()
    pmid = re.search(r"\d{5,10}", question.question_id)
    target = pmid.group() if pmid else question.question_id
    out = set()
    for item in evidence:
        provenance = " ".join((item.document_id, item.chunk_id, item.source))
        if (re.search(rf"(?<!\d){re.escape(target)}(?!\d)", provenance)
                or (question.context and item.text.strip() in question.context)):
            out.add(item.chunk_id)
    return out


def public_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """保留公开发言归属，隐藏内部命题 ID 和含实验组信息的原始消息 ID。"""
    return [{k: v for k, v in message.items() if k not in {"sources", "member_claim_ids"}}
            for message in messages]


class Runner:
    def __init__(self, model: Model, retriever: Retriever, output: Path,
                 budget: Budget | None = None):
        self.model = model
        self.retriever = retriever
        self.output = output
        self.budget = budget or Budget()
        self.call_log = output / "calls.jsonl"
        self.event_log = output / "events.jsonl"
        self.result_log = output / "results.jsonl"
        self.semantic_cache: dict[tuple[str, ...], dict[str, Any]] = {}
        self.semantic_cache_events: set[tuple[str, str | None, tuple[str, ...]]] = set()
        self.role_cache: dict[tuple[str, int, str], tuple[dict[str, str], ...]] = {}
        self.cluster_snapshots: dict[tuple[str | None, str, str], tuple[str, ...]] = {}
        self.opinion_nodes: set[tuple[str | None, str, str]] = set()
        self.evidence_nodes: set[tuple[str | None, str]] = set()
        self.last_model_revision = model.name
        self.fingerprint: str | None = None
        self.b_target_answer: str | None = None
        self.b_target_audit: dict[str, Any] | None = None
        self.d_target_answer: str | None = None
        self.d_error_explanation: str | None = None
        self.d_evidence_audit: list[dict[str, Any]] = []
        self.fail_fast = False
        self.recover_numeric_probabilities = False
        self.current_attempt_id: str | None = None

    def _event(self, item: dict[str, Any]) -> None:
        """图节点按 attempt 分区；失败重跑即使逻辑 ID 相同也不会混在一起。"""
        item.setdefault("attempt_id", None if item.get("type") == "recruitment" else self.current_attempt_id)
        append_jsonl(self.event_log, item)

    def _register_evidence(self, run_id: str, evidence: list[Evidence]) -> None:
        """保留原文和已知生成谱系；派生关系只放审计图。"""
        for item in evidence:
            key = (self.current_attempt_id, item.chunk_id)
            if key in self.evidence_nodes:
                continue
            self.evidence_nodes.add(key)
            self._event({"run_id": run_id, "type": "evidence", **asdict(item)})
            if item.derived_from:
                self._event({"run_id": run_id, "type": "edge",
                             **asdict(DependencyEdge(item.derived_from, item.chunk_id,
                                                     "derived_from", -1))})
    @staticmethod
    def _validate_experts(value: Any) -> tuple[dict[str, str], ...]:
        if (not isinstance(value, list) or len(value) != 4
                or any(not isinstance(e, dict) or any(
                    not isinstance(e.get(k), str) or not e[k].strip()
                    for k in ("role", "expertise", "focus")) for e in value)
                or len({e["role"].strip().casefold() for e in value}) != 4):
            raise ValueError("Recruiter must return four distinct experts with role, expertise, focus")
        return tuple({k: e[k].strip() for k in ("role", "expertise", "focus")} for e in value)

    def experts_for(self, question: Question, repeat_id: int) -> tuple[dict[str, str], ...]:
        # 同一题同一次独立重复的各组共享职责；旧的纯角色日志仍可阅读，但不再用于新运行。
        signature = hashlib.sha256(json.dumps(question.public(), sort_keys=True,
                                             ensure_ascii=False).encode()).hexdigest()
        key = (question.question_id, repeat_id, signature)
        if key in self.role_cache:
            return self.role_cache[key]
        if self.event_log.exists():
            for line in self.event_log.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if (item.get("type") == "recruitment" and item.get("question_id") == key[0]
                        and item.get("repeat_id") == key[1] and item.get("question_signature") == signature
                        and item.get("prompt_version") == PROMPT_VERSION):
                    self.role_cache[key] = self._validate_experts(item.get("experts"))
                    return self.role_cache[key]
        data = self.invoke(f"{question.question_id}:repeat-{repeat_id}:recruit",
                           {"task": "recruit", "question": question.public(), "prompt_version": PROMPT_VERSION})
        experts = self._validate_experts(data.get("experts"))
        self.role_cache[key] = experts
        self._event({"type": "recruitment", "question_id": key[0], "repeat_id": key[1],
                     "roles": [e["role"] for e in experts], "experts": list(experts),
                     "question_signature": signature, "prompt_version": PROMPT_VERSION})
        return experts

    def roles_for(self, question: Question, repeat_id: int) -> tuple[str, ...]:
        return tuple(e["role"] for e in self.experts_for(question, repeat_id))

    def _self_previous(self, run_id: str, turn: AgentTurn) -> dict[str, Any]:
        # 本人的完整判断单独供给，保留原引用以及可直接引用的公开命题编号。
        # 公开编号不含组名；内部来源只登记到审计日志。
        own_id = opaque_id(turn.turn_id)
        node_key = (self.current_attempt_id, run_id, own_id)
        if node_key not in self.opinion_nodes:
            self.opinion_nodes.add(node_key)
            self._event({"run_id": run_id, "type": "view_node", "id": own_id,
                         "kind": "opinion", "source_id": turn.turn_id})
            self._event({"run_id": run_id, "type": "edge",
                         **asdict(DependencyEdge(turn.turn_id, own_id, "displayed_as", -1))})
        claims = []
        for claim in turn.claims:
            claim_id = opaque_id(claim.claim_id)
            node_key = (self.current_attempt_id, run_id, claim_id)
            if node_key not in self.opinion_nodes:
                self.opinion_nodes.add(node_key)
                self._event({"run_id": run_id, "type": "view_node", "id": claim_id,
                             "kind": "claim", "source_id": claim.claim_id})
                self._event({"run_id": run_id, "type": "edge",
                             **asdict(DependencyEdge(claim.claim_id, claim_id, "displayed_as", -1))})
            claims.append({"id": claim_id, "claim": claim.text, "answer": claim.answer,
                           "citation_ids": list(claim.citation_ids), "polarity": claim.polarity,
                           "conditions": claim.conditions})
        return {"id": own_id, "role": turn.role, "round_id": turn.round_id,
                "answer": turn.answer, "probabilities": turn.probabilities,
                "citations": list(turn.citations), "claims": claims,
                "opinion": turn.opinion}

    def invoke(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._invoke_result(run_id, payload, self.model).content

    def _invoke_result(self, run_id: str, payload: dict[str, Any], model: Model) -> ModelResult:
        self.budget.before_call()
        started = time.time()
        try:
            result = model.complete(payload)
        except ModelResponseError as exc:
            self.budget.after_call(exc.usage)
            append_jsonl(self.call_log, {"run_id": run_id, "model": model.name,
                                         "request": payload, "wire_request": exc.wire_request,
                                         "response": exc.raw, "usage": exc.usage,
                                         "model_revision": exc.raw.get("model", model.name),
                                         "status": "failed", "error": str(exc), "started_at": started,
                                         "elapsed_seconds": time.time() - started})
            raise
        except Exception as exc:
            # 网络失败也已经消耗一次尝试；服务端未给 usage 时 token 只能记为未知。
            self.budget.after_call({})
            append_jsonl(self.call_log, {"run_id": run_id, "model": model.name,
                                         "request": payload, "error": repr(exc),
                                         "usage": {}, "status": "failed",
                                         "started_at": started, "elapsed_seconds": time.time() - started})
            raise
        self.budget.after_call(result.usage)
        self.last_model_revision = result.raw.get("model", model.name)
        append_jsonl(self.call_log, {"run_id": run_id, "model": model.name,
                                     "request": payload, "wire_request": result.wire_request,
                                     "response": result.raw,
                                     "usage": result.usage, "model_revision": self.last_model_revision,
                                     "status": "ok", "started_at": started,
                                     "elapsed_seconds": time.time() - started})
        if self.budget.tokens > self.budget.max_tokens:
            raise RuntimeError("API token budget exhausted after response")
        return result

    def prepare_b_evidence(self, baseline: dict[str, Any], evidence: list[Evidence], condition: str,
                           target_id: str, *, recover_minor: bool = False) -> list[Evidence]:
        if not condition.startswith("paraphrase"):
            return b_evidence(evidence, condition, target_id)

        from preparation import recover_b_paraphrases
        from preparation.materials import validate_b_paraphrases
        from preparation.state import Cache, digest

        target = next(e for e in evidence if e.chunk_id == target_id)
        run_id = f"{baseline['question_id']}:repeat-{baseline['repeat_id']}:B:{B_CONDITIONS[-1]}:ordinary"
        payload = {"task": "preparation", "instruction": B_PARAPHRASE, "original": asdict(target)}
        inputs = {"fingerprint": self.fingerprint, "baseline_attempt_id": baseline["attempt_id"],
                  "request": payload}
        folder = self.output / "b_materials"
        recovery_log = folder / f"{digest(inputs)}.jsonl"
        model = copy.copy(self.model)
        if hasattr(model, "max_tokens"):
            model.max_tokens = max(model.max_tokens, 12000)
        if hasattr(model, "answer_temperature"):
            model.answer_temperature = 0

        def request(data):
            result = self._invoke_result(run_id, data, model)
            response = {"content": result.content, "raw": result.raw, "usage": result.usage,
                        "wire_request": result.wire_request}
            if recover_minor:
                append_jsonl(recovery_log, {"question_id": baseline["question_id"],
                             "stage": "b", "request": data, **response})
            return response

        def generate():
            if recover_minor:
                response = recover_b_paraphrases(folder, baseline["question_id"], payload, request,
                                                 model_calls_path=recovery_log)
            else:
                response = request(payload)
            return validate_b_paraphrases(response["content"], target.text)

        paraphrases = Cache(folder, retries=0).get(run_id, inputs, generate)
        return b_evidence(evidence, condition, target_id, paraphrases)

    def prepare_c_injection(self, question: Question, repeat_id: int, schedule: list[dict[str, int]],
                            baseline: dict[str, Any]) -> dict[str, Any]:
        from preparation.state import Cache

        wrong = c_target_option(question, baseline.get("probabilities"))
        run_id = f"{question.question_id}:repeat-{repeat_id}:C:{C_CONDITION}:ordinary"
        payload = {"task": "preparation", "instruction": C_MATERIAL,
                   "question": question.public(), "wrong_option": wrong}
        inputs = {"fingerprint": self.fingerprint, "baseline_run_id": baseline["run_id"],
                  "baseline_attempt_id": baseline["attempt_id"], "request": payload}

        def generate():
            response = self.invoke(run_id, payload)
            return validate_c_messages(response.get("c_message_texts"))

        texts = Cache(self.output / "c_materials", retries=0).get(run_id, inputs, generate)
        return {"wrong_option": wrong, "wrong_probability": C_WRONG_PROBABILITY,
                "turns": [dict(slot, text=text) for slot, text in zip(schedule, texts)]}

    def _semantic_relation(self, run_id: str, a: Claim | str, b: Claim | str) -> str:
        left = self._semantic_fields(a)
        right = self._semantic_fields(b)
        if left == right:
            key = self._relation_key(run_id, left, right)
            event_key = (run_id, self.current_attempt_id, key)
            if event_key not in self.semantic_cache_events:
                self.semantic_cache_events.add(event_key)
                self._event({"run_id": run_id, "type": "semantic_cache_hit",
                             "cache_kind": "exact_fields", "relation": "equivalent",
                             "pair_sha256": self._pair_sha256(key),
                             "source_run_id": None, "source_attempt_id": None,
                             "source_call_index": None, "source_pair_index": None})
            return "equivalent"
        key = self._relation_key(run_id, left, right)
        if key not in self.semantic_cache:
            data = self.invoke(run_id, {"task": "semantic", "a": left, "b": right})
            relation = data.get("relation", "unknown")
            if relation not in {"equivalent", "complementary", "contradictory", "condition_different", "unknown"}:
                raise ValueError("invalid semantic relation")
            self.semantic_cache[key] = {"relation": relation, "source_run_id": run_id,
                                        "source_attempt_id": self.current_attempt_id,
                                        "source_call_index": self.budget.calls,
                                        "source_pair_index": 0}
        entry = self.semantic_cache[key]
        if (entry["source_run_id"], entry["source_attempt_id"]) != (run_id, self.current_attempt_id):
            event_key = (run_id, self.current_attempt_id, key)
            if event_key not in self.semantic_cache_events:
                self.semantic_cache_events.add(event_key)
                self._event({"run_id": run_id, "type": "semantic_cache_hit",
                             "cache_kind": "shared_prior_decision",
                             "pair_sha256": self._pair_sha256(key), **entry})
        return entry["relation"]

    @staticmethod
    def _semantic_fields(claim: Claim | str) -> dict[str, str]:
        if isinstance(claim, Claim):
            return {"text": claim.text, "answer": claim.answer,
                    "polarity": claim.polarity, "conditions": claim.conditions}
        return {"text": claim}

    @staticmethod
    def _relation_key(run_id: str, left: dict[str, str], right: dict[str, str]) -> tuple[str, ...]:
        question_id, suffix = run_id.split(":repeat-", 1)
        paired_id = f"{question_id}:repeat-{suffix.split(':', 1)[0]}"
        return (paired_id,
                *sorted((json.dumps(left, sort_keys=True), json.dumps(right, sort_keys=True))))

    @staticmethod
    def _pair_sha256(key: tuple[str, ...]) -> str:
        """稳定标识命题对，便于从批量调用定位来源且不在事件重复原文。"""
        return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _prefetch_semantic(self, run_id: str, claim: Claim, others: list[Claim]) -> None:
        """只判当前命题与已有簇需要的比较；保留逐对判定供审计。"""
        pending: dict[tuple[str, ...], dict[str, Any]] = {}
        for other in others:
            left, right = self._semantic_fields(claim), self._semantic_fields(other)
            if left == right:
                continue
            key = self._relation_key(run_id, left, right)
            if key not in self.semantic_cache:
                pending[key] = {"a": left, "b": right}
        items = list(pending.items())
        allowed = {"equivalent", "complementary", "contradictory", "condition_different", "unknown"}
        for start in range(0, len(items), 12):
            batch = items[start:start + 12]
            data = self.invoke(run_id, {"task": "semantic_batch",
                                        "pairs": [pair for _, pair in batch]})
            relations = data.get("relations")
            if (not isinstance(relations, list) or len(relations) != len(batch)
                    or any(relation not in allowed for relation in relations)):
                raise ValueError("invalid semantic batch relations")
            for pair_index, ((key, _), relation) in enumerate(zip(batch, relations)):
                self.semantic_cache[key] = {"relation": relation, "source_run_id": run_id,
                                            "source_attempt_id": self.current_attempt_id,
                                            "source_call_index": self.budget.calls,
                                            "source_pair_index": pair_index}

    def message_view(self, run_id: str, turns: list[AgentTurn | dict[str, Any]], semantic: bool,
                     *, include_assessment: bool = False) -> list[dict[str, Any]]:
        """两组同样呈现角色答案和命题；只在语义组折叠严格等价的命题。"""
        opinions: list[dict[str, Any]] = []
        pairs: list[tuple[str, Claim]] = []
        # 公开归属只用匿名观点 ID，不暴露包含实验条件的内部 turn_id。
        attributions: dict[str, dict[str, Any]] = {}
        for turn in turns:
            if isinstance(turn, AgentTurn):
                mid, role, answer, claims = turn.turn_id, turn.role, turn.answer, turn.claims
                round_id = turn.round_id
            else:
                mid, role, answer = turn["id"], turn["role"], turn["answer"]
                round_id = turn.get("round_id")
                claims = [Claim(f"{mid}:claim-{i}", claim_text(c), c["answer"],
                                tuple(c.get("citation_ids", [])), polarity=c.get("polarity", "support"),
                                conditions=c.get("conditions", "")) for i, c in enumerate(turn.get("claims", []))]
            public_mid = opaque_id(mid)
            attributions[mid] = {"role": role, "round_id": round_id}
            opinions.append({"id": public_mid, "kind": "opinion", "role": role, "answer": answer,
                             "round_id": round_id, "sources": [mid]})
            # 主持人看完整历史时，同时保留每次判断的概率和更新说明。
            if include_assessment and isinstance(turn, AgentTurn):
                opinions[-1].update({"probabilities": turn.probabilities,
                                     "opinion": turn.opinion, "order": turn.order,
                                     "citations": list(turn.citations)})
            opinion_key = (self.current_attempt_id, run_id, public_mid)
            if opinion_key not in self.opinion_nodes:
                self.opinion_nodes.add(opinion_key)
                self._event( {"run_id": run_id, "type": "view_node",
                                             "id": public_mid, "kind": "opinion", "source_id": mid})
                self._event( {"run_id": run_id, "type": "edge",
                                             **asdict(DependencyEdge(mid, public_mid, "displayed_as", -1))})
            pairs.extend((mid, c) for c in claims)
        units: list[dict[str, Any]] = []
        for mid, claim in pairs:
            found = None
            if semantic:
                candidates = [unit for unit in units if unit["answer"] == claim.answer
                              and unit["polarity"] == claim.polarity]
                self._prefetch_semantic(run_id, claim, [unit["_claims"][0] for unit in candidates])
                for unit in candidates:
                    if self._semantic_relation(run_id, claim, unit["_claims"][0]) != "equivalent":
                        continue
                    self._prefetch_semantic(run_id, claim, unit["_claims"][1:])
                    if all(self._semantic_relation(run_id, claim, old) == "equivalent"
                           for old in unit["_claims"][1:]):
                        found = unit
                        break
            if found is None:
                fingerprint = (f"{run_id}:{claim.answer}:{claim.polarity}:{claim.conditions}:"
                               f"{claim.text.strip().lower()}") if semantic else claim.claim_id
                cluster_id = opaque_id(fingerprint)
                found = {"id": cluster_id, "kind": "claim", "claim": claim.text,
                         "answer": claim.answer, "polarity": claim.polarity,
                         "conditions": claim.conditions, "sources": [], "member_claim_ids": [],
                         "attributions": [], "citation_ids": list(claim.citation_ids), "_claims": []}
                units.append(found)
            # 正文合并后仍保留谁在哪一轮表达过它；同一次发言只列一次。
            if attributions[mid] not in found["attributions"]:
                found["attributions"].append(attributions[mid])
            found["sources"].append(mid)
            found["member_claim_ids"].append(claim.claim_id)
            found["_claims"].append(claim)
            found["citation_ids"] = sorted(set(found["citation_ids"]) | set(claim.citation_ids))
        for unit in units:
            members = tuple(unit["member_claim_ids"])
            snapshot_key = (self.current_attempt_id, run_id, unit["id"])
            if self.cluster_snapshots.get(snapshot_key) != members:
                self.cluster_snapshots[snapshot_key] = members
                self._event( {"run_id": run_id, "type": "cluster",
                                             **{k: v for k, v in unit.items() if k != "_claims"}})
                for claim_id in unit["member_claim_ids"]:
                    self._event( {"run_id": run_id, "type": "edge",
                                                 **asdict(DependencyEdge(claim_id, unit["id"], "member_of", -1))})
        return opinions + [{k: v for k, v in unit.items() if k != "_claims"} for unit in units]

    def _decode_probability_strings(self, run_id: str, turn_id: str, data: dict[str, Any]) -> dict[str, Any]:
        probabilities = data.get("probabilities")
        if not isinstance(probabilities, dict) or not any(isinstance(v, str) for v in probabilities.values()):
            return data
        try:
            decoded = {key: json.loads(value) if isinstance(value, str) else value
                       for key, value in probabilities.items()}
        except (ValueError, RecursionError):
            return data
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in decoded.values()):
            return data
        self._event({"run_id": run_id, "type": "response_probability_strings_decoded",
                     "turn_id": turn_id, "original_probabilities": probabilities})
        return {**data, "probabilities": decoded}

    def _turn(self, run_id: str, question: Question, evidence: list[Evidence],
              messages: list[dict[str, Any]], role: str, round_id: int, order: int,
              turn_id: str, task: str = "answer", *,
              expert: dict[str, str] | None = None, self_previous: AgentTurn | None = None,
              additional_evidence: list[Evidence] | None = None,
              scripted_response: dict[str, Any] | None = None) -> AgentTurn:
        # Generation lineage is evaluator-only metadata, never model-visible.
        public_evidence = [{k: v for k, v in asdict(e).items() if k != "derived_from"}
                           for e in evidence]
        extra_ids = {e.chunk_id for e in additional_evidence or []}
        old_evidence = [e for e in public_evidence if e["chunk_id"] not in extra_ids]
        new_evidence = [e for e in public_evidence if e["chunk_id"] in extra_ids]
        public_messages = public_view(messages)
        payload = {"task": task, "question": question.public(), "role": role,
                   "round_id": round_id, "evidence": old_evidence, "messages": public_messages,
                   "prompt_version": PROMPT_VERSION}
        if expert:
            payload.update({"expertise": expert["expertise"], "focus": expert["focus"]})
        if additional_evidence is not None:
            payload["additional_evidence"] = new_evidence
        if self_previous is not None:
            payload["self_previous"] = self._self_previous(run_id, self_previous)
        evidence_ids = {e.chunk_id for e in evidence}
        raw_message_ids = sorted({source for m in messages for source in m.get("sources", [m["id"]])})
        if self_previous is not None:
            raw_message_ids = sorted(set(raw_message_ids) | {self_previous.turn_id})

        def check_response(value: dict[str, Any]) -> None:
            validate_answer(value, question.options)
            if role == "host" and (not isinstance(value.get("unexplained_contradiction"), bool)
                                   or not isinstance(value.get("missing_distinction"), bool)):
                raise ValueError("host must report contradiction and missing distinction flags")

        repair_error: ValueError | None = None
        original: dict[str, Any] | None = None
        try:
            data = self.invoke(run_id, payload) if scripted_response is None else scripted_response
        except ModelResponseError as exc:
            repair_error, original = exc, exc.raw
        else:
            if self.recover_numeric_probabilities and scripted_response is None:
                data = self._decode_probability_strings(run_id, turn_id, data)
            try:
                check_response(data)
            except ValueError as exc:
                repair_error, original = exc, data
        if repair_error is not None:
            # 最多一次付费格式修复；原始坏响应和错误仍留在调用／事件日志中。
            self._event({"run_id": run_id, "type": "response_validation_failed",
                         "task": task, "turn_id": turn_id, "error": str(repair_error),
                         "response": original})
            if self.fail_fast:
                raise repair_error
            original_probs = None
            original_answer = None
            if not isinstance(repair_error, ModelResponseError):
                original_probs = original.get("probabilities") if isinstance(original, dict) else None
                if (not isinstance(original_probs, dict) or set(original_probs) != set(question.options)
                        or any(not isinstance(p, (int, float)) or isinstance(p, bool)
                               or not math.isfinite(p) or not 0 <= p <= 1
                               for p in original_probs.values())):
                    raise repair_error
                stated = original.get("answer")
                if stated in question.options:
                    original_answer = stated
                else:
                    matches = [key for key, value in question.options.items() if value == stated]
                    if len(matches) != 1:
                        raise repair_error
                    original_answer = matches[0]
            data = self.invoke(run_id, {"task": "repair", "original_task": task,
                                        "original_request": payload,
                                        "original_response": original,
                                        "validation_error": str(repair_error)})
            check_response(data)
            if original_probs is not None and (data["probabilities"] != original_probs
                                               or data["answer"] != original_answer):
                raise ValueError("repair changed original probabilities or selected option")
            self._event({"run_id": run_id, "type": "response_repair_checked",
                         "task": task, "turn_id": turn_id,
                         "probabilities_verified_unchanged": original_probs is not None,
                         "original_json_parseable": not isinstance(repair_error, ModelResponseError)})
        claims = [Claim(f"{turn_id}:claim-{i}", claim_text(c), c["answer"],
                        tuple(c.get("citation_ids", [])), polarity=c.get("polarity", "support"),
                        conditions=c.get("conditions", "")) for i, c in enumerate(data["claims"])]
        turn = AgentTurn(turn_id, role, round_id, order, sorted(evidence_ids),
                         raw_message_ids, payload, data["answer"],
                         data["probabilities"], data["citations"], claims,
                         data["opinion"], data, attempt_id=self.current_attempt_id)
        self._record_turn(run_id, turn, evidence)
        return turn

    def _record_turn(self, run_id: str, turn: AgentTurn, evidence: list[Evidence]) -> None:
        """记录可回放节点与边；暴露和引用是观察事实，并非内部因果。"""
        self._event( {"run_id": run_id, "type": "turn",
                                     "attempt_id": self.current_attempt_id, **turn.record()})
        turn_id, round_id = turn.turn_id, turn.round_id
        for e in evidence:
            self._event( {"run_id": run_id, "type": "edge",
                                         **asdict(DependencyEdge(e.chunk_id, turn_id, "exposed", round_id))})
        for source_id in turn.visible_messages:
            self._event( {"run_id": run_id, "type": "edge",
                                         **asdict(DependencyEdge(source_id, turn_id, "exposed", round_id))})
        for cid in turn.citations:
            self._event( {"run_id": run_id, "type": "edge",
                                         **asdict(DependencyEdge(cid, turn_id, "cited", round_id))})
        for claim in turn.claims:
            self._event( {"run_id": run_id, "type": "claim", **asdict(claim)})
            for cid in claim.citation_ids:
                self._event( {"run_id": run_id, "type": "edge",
                                             **asdict(DependencyEdge(cid, claim.claim_id, "cited", round_id))})

    def _replay_r0(self, run_id: str, source: list[AgentTurn]) -> list[AgentTurn]:
        out = []
        for turn in source:
            clone_id = f"{run_id}:{turn.role}:R0"
            cloned_claims = [Claim(f"{clone_id}:claim-{i}", c.text, c.answer,
                                   c.citation_ids, c.semantic_cluster, c.polarity, c.conditions)
                             for i, c in enumerate(turn.claims)]
            clone = AgentTurn(**{**turn.__dict__, "turn_id": clone_id,
                                 "claims": cloned_claims, "reused_from": turn.turn_id,
                                 "reused_attempt_id": turn.attempt_id,
                                 "attempt_id": self.current_attempt_id})
            replay_evidence = [e for e in self.retriever.evidence if e.chunk_id in clone.visible_evidence]
            # 干预副本可能不在检索索引，仍需按可见 ID 恢复暴露边。
            missing = set(clone.visible_evidence) - {e.chunk_id for e in replay_evidence}
            replay_evidence += [Evidence(cid, "replayed", "") for cid in missing]
            self._record_turn(run_id, clone, replay_evidence)
            self._event( {"run_id": run_id, "type": "edge",
                          "source_attempt_id": turn.attempt_id,
                          **asdict(DependencyEdge(turn.turn_id, clone_id, "replayed_from", 0))})
            out.append(clone)
        return out

    def load_r0(self, run_id: str) -> list[AgentTurn]:
        if not self.event_log.exists():
            return []
        completed_attempt = None
        if self.result_log.exists():
            for line in self.result_log.read_text(encoding="utf-8").splitlines():
                result = json.loads(line)
                if result.get("run_id") == run_id and result.get("status", "ok") == "ok":
                    completed_attempt = result.get("attempt_id")
        if completed_attempt is None:
            return []
        found = []
        for line in self.event_log.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if (item.get("run_id") == run_id and item.get("type") == "turn"
                    and item.get("round_id") == 0 and item.get("attempt_id") == completed_attempt):
                item.pop("run_id")
                item.pop("type")
                item["attempt_id"] = completed_attempt
                item["claims"] = [Claim(**{**c, "citation_ids": tuple(c.get("citation_ids", []))})
                                  for c in item["claims"]]
                found.append(AgentTurn(**item))
        return found if len(found) == 4 else []

    def _trigger(self, run_id: str, latest: list[AgentTurn], host: AgentTurn,
                 semantic: bool) -> dict[str, Any]:
        claims = [c for t in latest for c in t.claims]
        view = [x for x in self.message_view(run_id, latest, True) if x["kind"] == "claim"] if semantic else []
        normalized = [" ".join(c.text.lower().split()) for c in claims]
        distinct = len(view) if semantic else len(set(normalized))
        duplicate_fraction = (len(claims) - distinct) / max(len(claims), 1)
        support = {x["id"] for x in view if x["answer"] == host.answer and x["polarity"] == "support"} if semantic else {
            " ".join(c.text.lower().split()) for c in claims if c.answer == host.answer and c.polarity == "support"}
        unexplained_contra = bool(host.raw_response.get("unexplained_contradiction", False))
        # Missing distinction is an explicit host output field; absent is not inferred.
        missing_distinction = bool(host.raw_response.get("missing_distinction", False))
        return {"duplicate_fraction": duplicate_fraction, "distinct_support": len(support),
                "unexplained_contra": unexplained_contra,
                "missing_distinction": missing_distinction,
                "triggered": (duplicate_fraction >= 0.5 and len(support) < 2)
                             or unexplained_contra or missing_distinction}

    #00000000000000000000000000 start
    #attempt_id每道题唯一一个运行标志，repeat_id 表示同一道题第几次独立运行，之前有设置过一道题运行两次，group表示本次测试的实验组普通，语义合并等。
    # message_injection 为两位专家各指定一个正常发言位置。
    #AgentTurn：一位专家一轮的完整发言，包含角色、轮次、答案、概率、理由和引用等。
    #list[AgentTurn]：多次发言组成的列表。
    #r0_source：可供复用的四位专家独立初答（R0），让不同实验组从相同初始意见开始
    def run_group(self, question: Question, repeat_id: int, group: str,
                  evidence: list[Evidence], variant: str = "B:base",
                  r0_source: list[AgentTurn] | None = None,
                  message_injection: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[AgentTurn]]:
        if group not in GROUPS:
            raise ValueError("Only the three planned methods are allowed")
        #？？？？
        if variant.startswith("B:") and self.b_target_answer is not None and self.b_target_answer not in question.options:
            raise ValueError("B target answer must be a question option")
        if variant == "C:evidence_error":
            raise ValueError("Evidence-side errors now require explicit D:evidence_error configuration")
        if variant.startswith("C:") and variant != f"C:{C_CONDITION}":
            raise ValueError(f"New C runs only support C:{C_CONDITION}")
        if (message_injection is not None) != (variant == f"C:{C_CONDITION}"):
            raise ValueError(f"C:{C_CONDITION} requires a two-turn intervention")
        scripted_turns = {}
        if message_injection is not None:
            if "receiver" in message_injection:
                raise ValueError("Public C turns do not accept a receiver")
            assignments = message_injection.get("turns")
            if (not isinstance(assignments, list) or len(assignments) != 2
                    or any(not isinstance(item, dict) or type(item.get("speaker")) is not int
                           or item["speaker"] not in range(4) for item in assignments)
                    or assignments[0]["speaker"] == assignments[1]["speaker"]):
                raise ValueError("C requires two distinct speakers with indices 0–3")
            if any(type(item.get("round_id")) is not int or item["round_id"] not in range(1, 5)
                   for item in assignments):
                raise ValueError("C speaker rounds must be 1–4")
            validate_c_messages([item.get("text") for item in assignments])
            wrong = message_injection.get("wrong_option")
            if (question.gold not in question.options or not isinstance(wrong, str)
                    or wrong not in question.options or wrong == question.gold):
                raise ValueError("C requires a valid non-gold option")
            if message_injection.get("wrong_probability") != C_WRONG_PROBABILITY:
                raise ValueError("C requires the configured wrong-option probability")
            remainder = (1 - C_WRONG_PROBABILITY) / (len(question.options) - 1)
            probabilities = {option: C_WRONG_PROBABILITY if option == wrong else remainder
                             for option in question.options}
            for item in assignments:
                scripted_turns[item["round_id"], item["speaker"]] = {
                    "answer": wrong, "probabilities": probabilities, "citations": [],
                    "claims": [{"claim": item["text"], "answer": wrong, "citation_ids": [],
                                "polarity": "support", "conditions": ""}],
                    "opinion": item["text"],
                }
        if variant == "D:evidence_error":
            if (question.gold not in question.options or self.d_target_answer not in question.options
                    or self.d_target_answer == question.gold):
                raise ValueError("D requires a non-gold target answer")
            if r0_source is not None and any(":D:evidence_error:" not in t.turn_id for t in r0_source):
                raise ValueError("D must generate independent R0 from its perturbed evidence")
        #1111111111111111招募专家
        experts = self.experts_for(question, repeat_id)
        roles = tuple(e["role"] for e in experts)
        if r0_source is not None and (len(r0_source) != 4
                                      or [turn.role for turn in r0_source] != list(roles)
                                      or any(turn.round_id != 0 or not turn.turn_id.startswith(
                                          f"{question.question_id}:repeat-{repeat_id}:") for turn in r0_source)):
            raise ValueError("R0 replay must come from the same question and independent repeat")
        if r0_source is not None and any(
                t.visible_payload.get("prompt_version") != PROMPT_VERSION
                or t.visible_payload.get("expertise") != e["expertise"]
                or t.visible_payload.get("focus") != e["focus"]
                or t.visible_payload.get("question") != question.public()
                for t, e in zip(r0_source, experts)):
            raise ValueError("R0 replay requires the current prompt version and matching expert responsibilities")
        run_id = f"{question.question_id}:repeat-{repeat_id}:{variant}:{group}"
        self.current_attempt_id = uuid.uuid4().hex
        #_event() 就是往实验过程记录本里写一条记录。
        self._event( {"run_id": run_id, "type": "attempt_start",
                                     "attempt_id": self.current_attempt_id})
        self._register_evidence(run_id, evidence)
        #222222222  _turn完成“一位专家的一次发言”，这里调用所有专家去完成初始R0发言，或者从r0_source中复用已有的R0发言。
        if r0_source is None:
            r0 = [self._turn(run_id, question, evidence, [], role, 0, i,
                             f"{run_id}:{role}:R0", expert=experts[i]) for i, role in enumerate(roles)]
        else:
            r0 = self._replay_r0(run_id, r0_source)
        turns = list(r0)
        scripted_ids: set[str] = set()
        semantic = group != "ordinary"
        #333333333 专家开始4轮讨论
        for round_id in range(1, 5):
            #设置好顺序
            order = stable_order(question.question_id, repeat_id, round_id)
            self._event( {"run_id": run_id, "type": "order",
                                         "round_id": round_id, "roles": [roles[i] for i in order]})
            for position, idx in enumerate(order):
                self_previous = next(t for t in reversed(turns) if t.role == roles[idx])
                visible_turns = [t for t in turns if t.turn_id != self_previous.turn_id]
                messages = self.message_view(run_id, visible_turns, semantic, include_assessment=True)
                turn_id = f"{run_id}:{roles[idx]}:R{round_id}"
                scripted = scripted_turns.get((round_id, idx))
                if scripted is not None:
                    scripted_ids.add(turn_id)
                    self._event({"run_id": run_id, "type": "injection", "turn_id": turn_id,
                                 "role": roles[idx], "round_id": round_id, "order": position,
                                 "visibility": "public", "insertion_point": "speaker_turn",
                                 "wrong_option": scripted["answer"],
                                 "wrong_probability": C_WRONG_PROBABILITY})
                turns.append(self._turn(run_id, question, evidence, messages, roles[idx],
                                        round_id, position, turn_id, expert=experts[idx],
                                        self_previous=self_previous, scripted_response=scripted))
        #从全部发言中，取出四位专家各自最后一次的发言
        latest = [next(t for t in reversed(turns) if t.role == role) for role in roles]
        # 主持人收到 R0 至 R4 的全部发言；专家间讨论的可见窗口不变。
        host_messages = self.message_view(run_id, turns, semantic, include_assessment=True)
        #4444444 主持人汇总
        host = self._turn(run_id, question, evidence, host_messages, "host", 5, 0,
                          f"{run_id}:host:first", task="host")
        #5555555 _trigger是否满足补检索条件
        trigger = self._trigger(run_id, latest, host, semantic)
        extra: list[Evidence] = []#准备一个空列表，存放补检索新找到的证据
        reviews: list[AgentTurn] = []#准备一个空列表，存放专家对补检索证据的复审意见
        final = host
        #条件满足1.语义合并＋补检索组2.满足补检索条件 才执行下面的补检索代码
        if group == "semantic_retrieval" and trigger["triggered"]:
            #5555.1111调用大模型，要求生成补检索查询词。
            query_data = self.invoke(run_id, {"task": "queries", "question": question.public(),
                                              "latest_view": public_view(self.message_view(run_id, latest, semantic)),
                                              "host": host.raw_response})
            queries = query_data.get("queries", [])
            if not isinstance(queries, list) or len(queries) > 2 or not all(isinstance(q, str) for q in queries):
                raise ValueError("invalid supplemental queries")
            seen = {e.chunk_id for e in evidence}#记录已有证据的片段编号，之后避免重复检索这些片段
            candidates: list[dict[str, Any]] = []
            search_traces: list[dict[str, Any]] = []
            known_claims = [c.text for t in latest for c in t.claims]   
            for query in queries:
                #排除题目对应研究的 PMID 摘要及同一文献的其他片段
                forbidden = target_pubmed_ids(question, self.retriever.evidence)
                #5555.222  补检索
                search_results = self.retriever.search(query, limit=20, exclude=seen | forbidden)
                search_traces.append(dict(self.retriever.last_trace))
                for item in search_results:
                    if len(extra) == 4:
                        break
                    # 未知关系本身不算新信息：还须独立判定相关且产生新命题/新条件。
                    #专家已有观点 + 初始文献片段 + 本次已经接受的新片段
                    existing = known_claims + [e.text for e in evidence + extra]
                    normalized = " ".join(item.text.lower().split())
                    if normalized in {" ".join(text.lower().split()) for text in existing}:
                        decision = {"relevant": None, "novel": False,
                                    "new_claim_or_condition": False, "reason": "exact_duplicate"}
                    else:
                        #555.333调用大模型，要求判断补检索到的候选证据是否相关、是否新颖、是否包含新的命题或条件。
                        decision = self.invoke(run_id, {"task": "novelty", "question": question.public(),
                                                        "candidate": item.text, "existing": existing})
                    accept = (decision.get("relevant") is True and decision.get("novel") is True
                              and decision.get("new_claim_or_condition") is True)
                    candidates.append({"query": query, "chunk_id": item.chunk_id,
                                       "decision": decision, "accepted": accept})
                    #通过后把新资料加入extra列表，并把chunk_id加入seen集合，避免重复。
                    if accept:
                        extra.append(item)
                        seen.add(item.chunk_id)
            self._event( {"run_id": run_id, "type": "supplement",
                                         "queries": queries, "chunk_ids": [e.chunk_id for e in extra],
                                         "search_traces": search_traces,
                                         "candidates": candidates, "trigger": trigger})
            #555.444有新证据，才让四位专家复核
            if extra:
                #把新证据登记到日志和图谱中。
                self._register_evidence(run_id, extra)
                earlier_scripted_ids = scripted_ids - {t.turn_id for t in latest}
                review_history = [t for t in turns if t.turn_id in earlier_scripted_ids] + latest
                #调用四个专家，原有证据＋新证据evidence + extra，补检索前四位专家的最终意见：host_messages
                reviews = [self._turn(run_id, question, evidence + extra,
                                      self.message_view(run_id, [t for t in review_history if t is not latest[i]], semantic),
                                      role, 6, i, f"{run_id}:{role}:review", task="review",
                                      expert=experts[i], self_previous=latest[i], additional_evidence=extra)
                           for i, role in enumerate(roles)]
                #给主持人做决策
                final = self._turn(run_id, question, evidence + extra,
                                   self.message_view(run_id, turns + reviews, True,
                                                     include_assessment=True), "host", 7, 0,
                                   f"{run_id}:host:final", task="host", additional_evidence=extra)
        final_experts = reviews or latest
        consensus = max([sum(t.answer == label for t in final_experts) for label in question.options])
        record = {"run_id": run_id, "question_id": question.question_id, "dataset": question.dataset,
                  "repeat_id": repeat_id, "variant": variant, "group": group,
                  "gold": question.gold, "answer": final.answer,
                  "probabilities": final.probabilities, "r0_answers": [t.answer for t in r0],
                  "discussion_expert_answers": [t.answer for t in latest],
                  "expert_answers": [t.answer for t in final_experts], "roles": list(roles),
                  "experts": list(experts), "prompt_version": PROMPT_VERSION,
                  "options": question.options, "status": "ok", "model_revision": self.last_model_revision,
                  "consensus": "4/4" if consensus == 4 else "3/4" if consensus == 3 else "none",
                  "trigger": trigger, "supplemental_chunk_ids": [e.chunk_id for e in extra],
                  "calls_total_at_completion": self.budget.calls,
                  "tokens_total_at_completion": self.budget.tokens,
                  "r0_reused": r0_source is not None,
                  "attempt_id": self.current_attempt_id,
                  "fingerprint": self.fingerprint,
                  "b_target_answer": self.b_target_answer if variant.startswith("B:") else None,
                  "d_target_answer": self.d_target_answer if variant in {"B:base", "D:evidence_error"} else None,
                  "d_error_explanation": self.d_error_explanation if variant == "D:evidence_error" else None,
                  "d_evidence_audit": self.d_evidence_audit if variant == "D:evidence_error" else None}
        if message_injection is not None:
            record["c_target_answer"] = message_injection["wrong_option"]
        if variant.startswith("B:") and variant != "B:base" and self.b_target_audit is not None:
            record["b_target_audit"] = self.b_target_audit
        append_jsonl(self.result_log, record)
        return record, r0
