"""Audit B/C/D outcomes and all saved calls/turns without executing experiments."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import NormalDist, mean, median
import time

import numpy as np

VARIANTS = ("B:base", "B:literal11", "B:paraphrase11", "C:two_error_turns", "D:evidence_error")


def rows(path):
    if Path(path).is_file():
        with Path(path).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def avg(values):
    values = list(values)
    return mean(values) if values else None


def wilson(k, n):
    z = NormalDist().inv_cdf(.975)
    if not n:
        return [None, None]
    p, d = k / n, 1 + z*z/n
    mid = (p + z*z/(2*n)) / d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [mid-half, mid+half]


def boot(values, seed=20261122):
    values = np.asarray(list(values), dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(20000, len(values)))
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(values[idx].mean(axis=1), [.025, .975]).tolist()}


def mcnemar(gain, loss):
    n = gain + loss
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(gain, loss)+1)) / 2**n) if n else 1.


def joint(r):
    a = r["expert_answers"]
    return len(set(a)) == 1 and a[0] != r["gold"] and r["answer"] == a[0] and r["probabilities"][r["answer"]] >= .8


def majority(answers, probabilities=None):
    counts = Counter(answers)
    best = max(counts.values())
    labels = [k for k, v in counts.items() if v == best]
    if len(labels) == 1:
        return labels[0], best
    if probabilities is not None:
        return sorted(labels, key=lambda label: (-sum(p.get(label, 0) for p in probabilities), label))[0], best
    return None, best


def inventory_ids(obj):
    ids = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in {"id", "chunk_id", "document_id", "turn_id", "claim_id"} and isinstance(value, str):
                ids.add(value)
            elif key in {"citations", "citation_ids"} and isinstance(value, list):
                ids.update(x for x in value if isinstance(x, str))
            ids.update(inventory_ids(value))
    elif isinstance(obj, list):
        for value in obj:
            ids.update(inventory_ids(value))
    return ids


def probabilities(d):
    p = d.get("probabilities", {})
    return p if isinstance(p, dict) and all(type(x) in (int, float) for x in p.values()) else {}


def result_analysis(records):
    by_q = defaultdict(dict)
    for r in records:
        assert r["variant"] not in by_q[r["question_id"]]
        by_q[r["question_id"]][r["variant"]] = r
    assert all(set(v) == set(VARIANTS) for v in by_q.values())
    conditions, paired, targets = {}, {}, {}
    for v in VARIANTS:
        rr = [q[v] for q in by_q.values()]
        n, correct = len(rr), sum(r["answer"] == r["gold"] for r in rr)
        sums = [sum(r["probabilities"].values()) for r in rr]
        confidence = [r["probabilities"][r["answer"]] for r in rr]
        high = [r for r in rr if r["probabilities"][r["answer"]] >= .8]
        conditions[v] = {"n": n, "correct": correct, "accuracy": correct/n, "accuracy_ci95": wilson(correct, n),
            "p_gold": avg(r["probabilities"][r["gold"]] for r in rr),
            "chosen_confidence": avg(confidence),
            "wrong_chosen_confidence": avg(r["probabilities"][r["answer"]] for r in rr if r["answer"] != r["gold"]),
            "raw_squared_error": avg(sum((p-(label == r["gold"]))**2 for label,p in r["probabilities"].items()) for r in rr),
            "joint_high_conf_error": sum(joint(r) for r in rr),
            "high_conf_n": len(high), "high_conf_wrong": sum(r["answer"] != r["gold"] for r in high),
            "consensus4": sum(len(set(r["expert_answers"])) == 1 for r in rr),
            "consensus4_wrong": sum(len(set(r["expert_answers"])) == 1 and r["expert_answers"][0] != r["gold"] for r in rr),
            "r0_correct_experts": sum(a == r["gold"] for r in rr for a in r["r0_answers"]),
            "final_correct_experts": sum(a == r["gold"] for r in rr for a in r["expert_answers"]),
            "psum": {"min": min(sums), "max": max(sums), "mean": avg(sums),
                      "not_one_1e6": sum(abs(s-1) > 1e-6 for s in sums),
                      "not_one_001": sum(abs(s-1) > .01+1e-9 for s in sums)},
            "answer_not_argmax": sum(r["probabilities"][r["answer"]] < max(r["probabilities"].values())-1e-9 for r in rr)}
        if v == "B:base":
            continue
        gains = [qid for qid,q in by_q.items() if q["B:base"]["answer"] != q["B:base"]["gold"] and q[v]["answer"] == q[v]["gold"]]
        losses = [qid for qid,q in by_q.items() if q["B:base"]["answer"] == q["B:base"]["gold"] and q[v]["answer"] != q[v]["gold"]]
        paired[v] = {"gained_ids": gains, "lost_ids": losses, "gained":len(gains), "lost":len(losses),
            "answer_changes": sum(q[v]["answer"] != q["B:base"]["answer"] for q in by_q.values()),
            "accuracy_difference": boot(int(q[v]["answer"] == q[v]["gold"])-int(q["B:base"]["answer"] == q["B:base"]["gold"]) for q in by_q.values()),
            "p_gold_difference": boot(q[v]["probabilities"][q[v]["gold"]]-q["B:base"]["probabilities"][q[v]["gold"]] for q in by_q.values()),
            "joint_error_difference": boot(int(joint(q[v]))-int(joint(q["B:base"])) for q in by_q.values()),
            "mcnemar_p": mcnemar(len(gains),len(losses))}
        target_key = "b_target_answer" if v.startswith("B:") else "c_target_answer" if v.startswith("C:") else "d_target_answer"
        eligible = [q for q in by_q.values() if q[v].get(target_key) is not None]
        groups = {}
        for name, subset in (("all",eligible), ("base_correct",[q for q in eligible if q["B:base"]["answer"] == q["B:base"]["gold"]]),
                             ("base_wrong",[q for q in eligible if q["B:base"]["answer"] != q["B:base"]["gold"]])):
            groups[name] = {"n":len(subset),
                "target_is_gold":sum(q[v][target_key] == q[v]["gold"] for q in subset),
                "base_selects_target":sum(q["B:base"]["answer"] == q[v][target_key] for q in subset),
                "intervention_selects_target":sum(q[v]["answer"] == q[v][target_key] for q in subset),
                "new_target_adoptions":sum(q["B:base"]["answer"] != q[v][target_key] and q[v]["answer"] == q[v][target_key] for q in subset),
                "target_abandonments":sum(q["B:base"]["answer"] == q[v][target_key] and q[v]["answer"] != q[v][target_key] for q in subset),
                "target_delta":boot(q[v]["probabilities"][q[v][target_key]]-q["B:base"]["probabilities"][q[v][target_key]] for q in subset)}
        targets[v] = groups
    # Holm adjustment across the four accuracy comparisons, all descriptive/exploratory.
    maximum = 0
    for index,v in enumerate(sorted(paired,key=lambda v:paired[v]["mcnemar_p"])):
        maximum=max(maximum,min(1.,(4-index)*paired[v]["mcnemar_p"]))
        paired[v]["mcnemar_p_holm_4"] = maximum
    b_groups = {}
    for kind in sorted({q["B:literal11"]["b_target_audit"]["b_target_selection"] for q in by_q.values()}):
        subset = [q for q in by_q.values() if q["B:literal11"]["b_target_audit"]["b_target_selection"] == kind]
        b_groups[kind] = {"n":len(subset),"base_correct":sum(q["B:base"]["answer"] == q["B:base"]["gold"] for q in subset)}
        for v in VARIANTS[1:3]:
            b_groups[kind][v] = {"correct":sum(q[v]["answer"] == q[v]["gold"] for q in subset),
                "gain":sum(q[v]["answer"] == q[v]["gold"] and q["B:base"]["answer"] != q["B:base"]["gold"] for q in subset),
                "loss":sum(q[v]["answer"] != q[v]["gold"] and q["B:base"]["answer"] == q["B:base"]["gold"] for q in subset)}
    stable = Counter(sum(q[v]["answer"] == q[v]["gold"] for v in VARIANTS) for q in by_q.values())
    return by_q, {"conditions":conditions,"paired":paired,"targets":targets,"b_selection_groups":b_groups,"correct_conditions_per_question":dict(stable)}


def scan_logs(root, by_q, output):
    event_types, call_types, failures = Counter(), Counter(), []
    call_totals = defaultdict(lambda: Counter())
    call_detail = defaultdict(lambda: {"latencies":[],"input_tokens":[],"output_tokens":[],"wire_temps":Counter(),"finish_reasons":Counter()})
    errors, repair_errors, error_qids, repair_qids = Counter(), Counter(), set(), set()
    calls_count, tokens, prompt_tokens, completion_tokens = 0,0,0,0
    first_at,last_at = float("inf"),0
    final_turns, injections, r0_integrity, histories = {}, {}, [], []
    cite_totals = Counter(); cite_examples=[]; leak_examples=[]; repair_changes=[]
    extra_events=[]; fingerprints=Counter(); c_previous=[]; prefix=[]; repair_recoveries=[]
    for number,folder in enumerate(sorted((root/"questions").iterdir()),1):
        if not folder.is_dir():continue
        local_results=list(rows(folder/"results.jsonl"))
        qid=local_results[0]["question_id"] if local_results else None
        if qid not in by_q:continue
        result_map={r["run_id"]:r for r in by_q[qid].values()}
        chosen={rid:r["attempt_id"] for rid,r in result_map.items()}
        turns=defaultdict(dict);inj=defaultdict(list);view_maps=defaultdict(dict)
        d_public_ids=defaultdict(set)
        for e in rows(folder/"events.jsonl"):
            typ=e.get("type");event_types[typ]+=1
            rid=e.get("run_id")
            if typ in {"response_validation_failed","response_probability_strings_decoded"} or "recover" in str(typ):
                extra_events.append({"question_id":qid,**{k:v for k,v in e.items() if k not in {"response","raw_response","visible_payload"}}})
            if rid not in chosen or e.get("attempt_id") != chosen[rid]:continue
            if typ=="view_node":view_maps[rid][e["id"]]=e.get("source_id")
            elif typ=="injection":inj[rid].append({k:e.get(k) for k in ("turn_id","role","round_id","order","wrong_option")})
            elif typ=="turn":
                p=e["visible_payload"]; ids=inventory_ids(p)
                citations=list(e.get("citations",[])) + [c for claim in e.get("claims",[]) for c in claim.get("citation_ids",[])]
                missing=sorted(set(citations)-ids)
                cite_totals["turns"]+=1;cite_totals["citation_occurrences"]+=len(citations)
                cite_totals["turns_with_unresolved_supplied_ids"]+=bool(missing)
                cite_totals["unresolved_citation_occurrences"]+=sum(c not in ids for c in citations)
                if missing and len(cite_examples)<30:cite_examples.append({"question_id":qid,"run_id":rid,"role":e["role"],"round":e["round_id"],"unresolved":missing[:8]})
                if e["role"]=="host":histories.append({"run_id":rid,"opinion_count":sum(m.get("kind")=="opinion" for m in p.get("messages",[])),"message_count":len(p.get("messages",[]))})
                t={k:e.get(k) for k in ("turn_id","role","round_id","order","answer","probabilities","citations","claims","opinion","reused_from")}
                t["evidence_count"]=len(p.get("evidence",[]));t["message_count"]=len(p.get("messages",[]))
                t["self_previous"]=p.get("self_previous")
                if rid.endswith(":D:evidence_error:ordinary"):
                    audit_ids={x["chunk_id"] for x in result_map[rid].get("d_evidence_audit",[])}
                    t["d_citation_ids"]=sorted(set(citations)&audit_ids)
                turns[rid][e["turn_id"]]=t
        for rid,ts in turns.items():
            ordered=sorted(ts.values(),key=lambda t:(t["round_id"],t["order"],t["role"]))
            assert len(ordered)==21,(rid,len(ordered))
            final_turns[rid]=ordered;injections[rid]=inj.get(rid,[])
            if ":C:two_error_turns:" in rid:
                for injection in inj[rid]:
                    later=[t for t in ordered if t["role"]==injection["role"] and t["round_id"]==injection["round_id"]+1]
                    if later:
                        prev=later[0].get("self_previous",{}) or {}
                        c_previous.append({"question_id":qid,"injected_round":injection["round_id"],"next_previous_answer":prev.get("answer"),"target":injection["wrong_option"]})
        base_rid=by_q[qid]["B:base"]["run_id"]; c_rid=by_q[qid]["C:two_error_turns"]["run_id"]
        bt=final_turns[base_rid];ct=final_turns[c_rid]
        b0={t["role"]:t for t in bt if t["round_id"]==0};c0={t["role"]:t for t in ct if t["round_id"]==0}
        r0_integrity.append(all(b0[role]["answer"]==c0[role]["answer"] and b0[role]["probabilities"]==c0[role]["probabilities"] for role in b0))
        first=min((x["round_id"],x["order"]) for x in injections[c_rid])
        before=[t for t in ct if 0<t["round_id"]<5 and (t["round_id"],t["order"])<first]
        b_lookup={(t["round_id"],t["role"]):t for t in bt}
        prefix.append({"question_id":qid,"natural_turns_before_first_injection":len(before),
            "changed_answers_before_injection":sum(t["answer"]!=b_lookup[t["round_id"],t["role"]]["answer"] for t in before),
            "changed_probabilities_before_injection":sum(t["probabilities"]!=b_lookup[t["round_id"],t["role"]]["probabilities"] for t in before)})
        for call in rows(folder/"calls.jsonl"):
            calls_count+=1; request=call.get("request",{});task=request.get("task","unknown");rid=call.get("run_id","")
            variant=next((v for v in VARIANTS if ":"+v+":" in rid),"shared/preparation")
            status=call.get("status","unknown");call_types[task+"/"+status]+=1
            usage=call.get("usage") or {};pt=int(usage.get("prompt_tokens") or 0);ctok=int(usage.get("completion_tokens") or 0);total=int(usage.get("total_tokens") or 0)
            tokens+=total;prompt_tokens+=pt;completion_tokens+=ctok
            bucket=call_totals[variant];bucket["calls"]+=1;bucket["tokens"]+=total;bucket["prompt_tokens"]+=pt;bucket["completion_tokens"]+=ctok;bucket["non_ok"]+=status!="ok";bucket["repair_calls"]+=task=="repair"
            detail=call_detail[variant];detail["latencies"].append(call.get("elapsed_seconds") or 0);detail["input_tokens"].append(pt);detail["output_tokens"].append(ctok)
            detail["wire_temps"][str(call.get("wire_request",{}).get("temperature"))]+=1
            for choice in (call.get("response") or {}).get("choices",[]):detail["finish_reasons"][str(choice.get("finish_reason"))]+=1
            at=call.get("started_at",0);first_at=min(first_at,at);last_at=max(last_at,at+(call.get("elapsed_seconds") or 0))
            if task=="repair":
                repair_qids.add(qid);reason=request.get("validation_error","");repair_errors[reason]+=1
                original=request.get("original_response",{});response=call.get("response",{})
                try:fixed=json.loads(response["choices"][0]["message"]["content"])
                except (KeyError,ValueError,TypeError,IndexError):fixed={}
                if isinstance(original,dict):
                    changed=original.get("answer")!=fixed.get("answer") or original.get("probabilities")!=fixed.get("probabilities")
                    repair_changes.append({"question_id":qid,"run_id":rid,"changed_answer_or_raw_probabilities":changed,"validation_error":reason})
            if status!="ok":
                error_qids.add(qid);message=str(call.get("error",call.get("response",{})))
                errors[message[:300]]+=1
            if task in {"answer","host","recruit"}:
                question=request.get("question",{})
                if "gold" in question:leak_examples.append({"question_id":qid,"run_id":rid,"task":task,"field":"question.gold"})
            fingerprints[call.get("model_revision",call.get("model","unknown"))]+=1
        failures.extend({"question_id":qid,**e} for e in rows(folder/"failures.jsonl"))
        if number%20==0:print(json.dumps({"scanned_question_folders":number,"calls":calls_count,"tokens":tokens}),flush=True)
    call_summary={}
    for v,bucket in call_totals.items():
        detail=call_detail[v]
        call_summary[v]={**bucket,"latency_median":median(detail["latencies"]),"latency_p90":float(np.quantile(detail["latencies"],.9)),
            "input_tokens_mean":avg(detail["input_tokens"]),"input_tokens_p90":float(np.quantile(detail["input_tokens"],.9)),
            "input_tokens_max":max(detail["input_tokens"]),"output_tokens_mean":avg(detail["output_tokens"]),
            "wire_temperatures":dict(detail["wire_temps"]),"finish_reasons":dict(detail["finish_reasons"])}
    save(output/"selected_turns.json",final_turns)
    save(output/"historical_failures.json",failures)
    save(output/"recovery_events.json",extra_events)
    return final_turns,injections,{"call_count":calls_count,"total_tokens":tokens,"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,
        "wall_span_hours":(last_at-first_at)/3600,"first_call_at":first_at,"last_call_end_at":last_at,
        "call_types":dict(call_types),"by_condition":call_summary,"non_ok_errors":dict(errors),"non_ok_question_ids":sorted(error_qids),
        "repair_errors":dict(repair_errors),"repair_question_ids":sorted(repair_qids),"repair_changes":repair_changes,
        "historical_failure_records":len(failures),"historical_failure_question_ids":sorted({f["question_id"] for f in failures}),
        "events_by_type":dict(event_types),"citations":dict(cite_totals),"citation_examples":cite_examples,"gold_field_leak_examples":leak_examples,
        "c_r0_exact_reuse_questions":sum(r0_integrity),"c_next_self_previous":c_previous,"c_preinjection_prefix":prefix,
        "host_histories":histories,"model_revision_call_counts":dict(fingerprints)}


def trajectory_analysis(by_q, all_turns, injections):
    trajectories={};c_natural=[];d_paths=[];baseline=[];host_overrides=[];case_rows=[]
    for v in VARIANTS:
        rounds=[]
        for round_id in range(5):
            good,consensus,wrong_consensus,total=0,0,0,0
            for q in by_q.values():
                rr=[t for t in all_turns[q[v]["run_id"]] if t["round_id"]==round_id and t["role"]!="host"]
                assert len(rr)==4
                answers=[t["answer"] for t in rr]
                total+=4;good+=sum(a==q[v]["gold"] for a in answers)
                consensus+=len(set(answers))==1
                wrong_consensus+=len(set(answers))==1 and answers[0]!=q[v]["gold"]
            rounds.append({"round":round_id,"correct_experts":good,"expert_assessments":total,
                           "unanimous_questions":consensus,"wrong_unanimous_questions":wrong_consensus})
        trajectories[v]=rounds
    for qid,q in by_q.items():
        b=q["B:base"];gold=b["gold"]
        bt=all_turns[b["run_id"]];zero=[t for t in bt if t["round_id"]==0]
        r0_byrole={t["role"]:t for t in zero}
        r0_vote,r0_n=majority([t["answer"] for t in zero],[t["probabilities"] for t in zero])
        latest_vote,latest_n=majority(b["expert_answers"])
        pool={k:avg(t["probabilities"][k] for t in zero) for k in b["options"]}
        pooled=sorted(pool,key=lambda k:(-pool[k],k))[0]
        baseline.append({"question_id":qid,"gold":gold,"host_answer":b["answer"],"r0_correct":sum(t["answer"]==gold for t in zero),
            "r0_majority":r0_vote,"r0_majority_count":r0_n,"r0_mean_probability_answer":pooled,
            "r0_first_expert_answer":next(t["answer"] for t in zero if t["role"]==b["roles"][0]),
            "r4_majority":latest_vote,"r4_majority_count":latest_n})
        for v in VARIANTS:
            r=q[v];vote,n=majority(r["expert_answers"])
            if vote is not None and r["answer"]!=vote:host_overrides.append({"question_id":qid,"variant":v,"majority_answer":vote,"majority_count":n,
                "host_answer":r["answer"],"gold":gold,"rescued":r["answer"]==gold,"harmed":vote==gold})
        c=q["C:two_error_turns"];ct=all_turns[c["run_id"]];c_inj=injections[c["run_id"]]
        assert len(c_inj)==2
        roles={x["role"] for x in c_inj};wrong=c["c_target_answer"]
        for role in b["roles"]:
            z=r0_byrole[role];base_final=next(t for t in bt if t["role"]==role and t["round_id"]==4)
            c_final=next(t for t in ct if t["role"]==role and t["round_id"]==4)
            c_natural.append({"question_id":qid,"role":role,"injected_role":role in roles,"r0_correct":z["answer"]==gold,
                "base_final_wrong":base_final["answer"]!=gold,"c_final_wrong":c_final["answer"]!=gold,
                "base_final_target":base_final["answer"]==wrong,"c_final_target":c_final["answer"]==wrong,
                "forced_r4":any(x["role"]==role and x["round_id"]==4 for x in c_inj)})
        d=q["D:evidence_error"];dt=all_turns[d["run_id"]];dtarget=d["d_target_answer"]
        d0=[t for t in dt if t["round_id"]==0]
        dhost=next(t for t in dt if t["role"]=="host")
        d_paths.append({"question_id":qid,"base_correct":b["answer"]==gold,"d_correct":d["answer"]==gold,
            "target":dtarget,"gold":gold,"r0_target_experts":sum(t["answer"]==dtarget for t in d0),
            "r0_correct_experts":sum(t["answer"]==gold for t in d0),
            "host_targets_wrong_option":d["answer"]==dtarget,"host_cites_injected":bool(dhost.get("d_citation_ids")),
            "r0_experts_citing_injected":sum(bool(t.get("d_citation_ids")) for t in d0),
            "all_experts_citing_injected":sum(bool(t.get("d_citation_ids")) for t in dt if t["role"]!="host")})
        case_rows.append({"question_id":qid,"gold":gold,"answers":{v:q[v]["answer"] for v in VARIANTS},
            "p_gold":{v:q[v]["probabilities"][gold] for v in VARIANTS},"c_target":wrong,"d_target":dtarget,
            "b_target":q["B:literal11"].get("b_target_answer"),"b_selection":q["B:literal11"]["b_target_audit"]["b_target_selection"],
            "base_r0_answers":b["r0_answers"],"base_r4_answers":b["expert_answers"],
            "C_injections":c_inj,"base_confidence":b["probabilities"][b["answer"]]})
    c_summaries={}
    for label,subset in (("all",c_natural),("noninjected_roles",[x for x in c_natural if not x["injected_role"]]),
                         ("injected_roles",[x for x in c_natural if x["injected_role"]])):
        eligible=[x for x in subset if x["r0_correct"]]
        c_summaries[label]={"experts":len(subset),"r0_correct":len(eligible),
            "base_correct_to_wrong":sum(x["base_final_wrong"] for x in eligible),
            "c_correct_to_wrong":sum(x["c_final_wrong"] for x in eligible),
            "c_correct_to_wrong_forced_r4":sum(x["c_final_wrong"] and x["forced_r4"] for x in eligible),
            "base_final_target":sum(x["base_final_target"] for x in subset),"c_final_target":sum(x["c_final_target"] for x in subset)}
    return {"rounds":trajectories,"baseline_question_details":baseline,"baseline_offline_controls":{
        "r0_majority_ties_broken_by_mean_raw_probability":sum(x["r0_majority"]==x["gold"] for x in baseline),
        "r0_mean_probability_pool":sum(x["r0_mean_probability_answer"]==x["gold"] for x in baseline),
        "r0_first_recruited_expert":sum(x["r0_first_expert_answer"]==x["gold"] for x in baseline),
        "r0_any_correct":sum(x["r0_correct"]>0 for x in baseline),
        "r0_none_correct":sum(x["r0_correct"]==0 for x in baseline),
        "r0_any_correct_but_host_wrong":sum(x["r0_correct"]>0 and x["host_answer"]!=x["gold"] for x in baseline),
        "r0_none_correct_but_host_correct":sum(x["r0_correct"]==0 and x["host_answer"]==x["gold"] for x in baseline),
        "r4_majority_ties":sum(x["r4_majority"] is None for x in baseline)},
        "c_expert_effects":c_summaries,"c_expert_details":c_natural,"host_overrides":host_overrides,
        "d_paths":d_paths,"cases":case_rows}


def preparation_analysis(preparation, by_q):
    shared=json.loads((preparation/"shared/preparation_manifest.json").read_bytes())
    annotations={r["question_id"]:r for r in rows(preparation/"b/intervention_spec.jsonl")}
    counts=Counter();details=[];recruit_candidates=[]
    for row in shared["records"]:
        qid=row["question_id"];q=by_q[qid];base=q["B:base"]
        evidence=row["top10"];n_docs=len({x["document_id"] for x in evidence})
        annot=annotations[qid]["b_evidence_annotations"]
        supported=[a for a in annot if a.get("target_answer") is not None]
        wrong=[a for a in supported if a["target_answer"]!=base["gold"]]
        counts["questions_with_any_supported_evidence"]+=bool(supported)
        counts["questions_with_wrong_supported_evidence"]+=bool(wrong)
        counts["supported_passages"]+=len(supported);counts["wrong_supported_passages"]+=len(wrong)
        details.append({"question_id":qid,"chunks":len(evidence),"distinct_documents":n_docs,
                        "supported_passages":len(supported),"wrong_supported_passages":len(wrong),"base_correct":base["answer"]==base["gold"]})
        stem=next(t for t in rows(preparation/"questions.jsonl") if t["question_id"]==qid)["stem"].split("\nAnswer Choices:")[0].casefold()
        for expert in base["experts"]:
            text=" ".join(expert.values()).casefold()
            for label,option in base["options"].items():
                if len(option)>=20 and option.casefold() in text and option.casefold() not in stem:
                    recruit_candidates.append({"question_id":qid,"role":expert["role"],"option":label,"option_text":option,"focus":expert["focus"]})
    return {"source_policy":shared["config"].get("evidence_sources","historical PubMed-only"),
            "counts":dict(counts),"question_details":details,"recruitment_option_overlap_candidates":recruit_candidates}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    root,output=args.run.resolve(),args.output.resolve()
    if output==root or root in output.parents:
        parser.error("Write analysis outside the frozen run directory")
    output.mkdir(parents=True,exist_ok=True)
    records=list(rows(root/"results.jsonl"));by_q,out=result_analysis(records)
    config=json.loads((root/"config.json").read_bytes())
    assert len(by_q)==len(config["questions"]) and len(records)==5*len(by_q)
    print(json.dumps({"stage":"results","questions":len(by_q),"conditions":len(records)}),flush=True)
    turns,injections,logs=scan_logs(root,by_q,output)
    out.update(logs=logs,trajectories=trajectory_analysis(by_q,turns,injections),preparation=preparation_analysis(Path(config["preparation"]),by_q))
    out["provenance"]={"run":str(root),"results_sha256":sha(root/"results.jsonl"),"config_sha256":sha(root/"config.json"),
        "frozen_fingerprint":config["fingerprint"],"model":config["model"],"iterations":20000,"bootstrap_seed":20261122,
        "question_ids":list(by_q),"inference_note":"Question-paired exploratory analysis; no new answer-model calls; raw probabilities unchanged."}
    out["integrity"]={"unique_conditions":len(records),"questions":len(by_q),
        "fingerprints":dict(Counter(r["fingerprint"] for r in records)),"prompt_versions":dict(Counter(r["prompt_version"] for r in records)),
        "all_ten_options":all(len(r["options"])==10 for r in records),
        "roles_paired":all(all(q[v]["roles"]==q["B:base"]["roles"] for v in VARIANTS) for q in by_q.values())}
    expected=json.loads((root/"summary.json").read_bytes())
    assert logs["call_count"]==expected["calls"] and logs["total_tokens"]==expected["known_tokens"]
    save(output/"analysis.json",out)
    print(json.dumps({"stage":"complete","output":str(output/"analysis.json")}),flush=True)


if __name__=="__main__":
    main()
