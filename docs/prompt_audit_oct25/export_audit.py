"""离线导出提示词审查材料；不调用模型，不读取金标，不计算准确率。"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/experiment_a_single_fixed_oct12"
OUT = Path(__file__).resolve().parent
QUESTIONS = ("Text-774", "Text-592", "Text-1461")


def read_jsonl(name):
    return [json.loads(line) for line in (SOURCE / name).read_text(encoding="utf-8").splitlines()]


def main():
    calls = read_jsonl("calls.jsonl")
    events = read_jsonl("events.jsonl")
    # 用完成标记确定有效尝试，避免把重启前的半道题算成额外专家。
    completed = {row["run_id"]: row["attempt_id"] for row in read_jsonl("results.jsonl")}
    summary = []
    for question in QUESTIONS:
        run_id = f"{question}:repeat-1:natural:ordinary"
        turns = [row for row in events if row.get("type") == "turn"
                 and row.get("run_id") == run_id
                 and row.get("attempt_id") == completed[run_id]]
        assert len(turns) == 21, (question, len(turns))
        lines = [f"# {question} 普通组：有效尝试的完整交互", "",
                 "含实际 system/user 消息及服务端响应；未导出金标。", ""]
        aligned = []
        for turn in turns:
            matches = [(i, row) for i, row in enumerate(calls, 1)
                       if row.get("run_id") == run_id
                       and row.get("request") == turn["visible_payload"]
                       and row.get("response", {}).get("choices")
                       and json.loads(row["response"]["choices"][0]["message"]["content"]) == turn["raw_response"]]
            assert len(matches) == 1, (turn["turn_id"], len(matches))
            line, call = matches[0]
            aligned.append((turn, line))
            lines += [f"## R{turn['round_id']} · {turn['role']} · calls.jsonl 第 {line} 行", "",
                      "### 实际请求", "", "```json",
                      json.dumps(call["wire_request"], ensure_ascii=False, indent=2), "```", "",
                      "### 完整响应", "", "```json",
                      json.dumps(call["response"], ensure_ascii=False, indent=2), "```", ""]
        (OUT / f"{question}_ordinary_full.md").write_text("\n".join(lines), encoding="utf-8")
        for round_id in range(5):
            batch = [(turn, line) for turn, line in aligned if turn["round_id"] == round_id]
            assert len(batch) == 4
            texts = [set(c["text"] for c in turn["claims"]) for turn, _ in batch]
            summary.append({"question_id": question, "round": round_id,
                            "call_lines": [line for _, line in batch],
                            "claim_text_counts": [len(s) for s in texts],
                            "exact_text_shared_by_all_four": len(set.intersection(*texts))})
    manifest = {"scope": "Three completed ordinary-group attempts, 63 full turns; exact text only, no correctness scoring",
                "source_hashes": {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
                                  for name in ("calls.jsonl", "events.jsonl", "results.jsonl")},
                "rounds": summary}
    (OUT / "audit_counts.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Exported 63 matched request/response pairs and 15 round summaries; no API calls.")


if __name__ == "__main__":
    main()
