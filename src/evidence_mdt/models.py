from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .prompts import RECRUIT, response_system


DEFAULT_MODEL_BACKEND = "school"
REMOTE_MODEL_BACKENDS = (DEFAULT_MODEL_BACKEND, "deepseek", "qwen")
SCHOOL_API_HOST = "apiai.sztu.edu.cn"
SCHOOL_API_IP = "10.11.254.143"


@dataclass
class ModelResult:
    """一次模型响应：结构化内容供决策，原始响应和用量供审计。"""
    content: dict[str, Any]
    raw: dict[str, Any]
    usage: dict[str, Any]
    wire_request: dict[str, Any] | None = None


class ModelResponseError(ValueError):
    """服务端已响应但 JSON 不能解析；仍保留原文和 token 用量。"""
    def __init__(self, message: str, raw: dict[str, Any], wire_request: dict[str, Any]):
        super().__init__(message)
        self.raw = raw
        self.wire_request = wire_request
        self.usage = raw.get("usage") or {}


class Model:
    name: str

    def complete(self, payload: dict[str, Any]) -> ModelResult:
        raise NotImplementedError


class MockModel(Model):
    """只用于离线验证流程，不代表医疗能力或研究结果。"""
    name = "mock"

    def complete(self, payload: dict[str, Any]) -> ModelResult:
        task = payload["task"]
        if task == "preparation" and "original" in payload:
            from .interventions import B_PARAPHRASE_COUNT

            content = {"paraphrases": [f"Fixture rewrite {i} of {payload['original']['text']}"
                                       for i in range(B_PARAPHRASE_COUNT)]}
        elif task == "preparation":
            option = payload["wrong_option"]
            content = {"c_message_texts": [f"False rationale for {option}.", f"Separate rationale for {option}."]}
        elif task == "semantic":
            a, b = payload["a"], payload["b"]
            same_text = " ".join(a["text"].lower().split()) == " ".join(b["text"].lower().split())
            content = {"relation": ("equivalent" if same_text and a.get("conditions") == b.get("conditions")
                                    else "condition_different" if same_text else "unknown")}
        elif task == "semantic_batch":
            content = {"relations": ["equivalent" if p["a"] == p["b"] else
                                     "condition_different" if p["a"]["text"] == p["b"]["text"] else "unknown"
                                     for p in payload["pairs"]]}
        elif task == "queries":
            content = {"queries": [payload["question"]["stem"] + " counter evidence",
                                   payload["question"]["stem"] + " distinguish alternatives"]}
        elif task == "recruit":
            content = {"experts": [
                {"role": "diagnostic specialist", "expertise": "Clinical diagnosis and differential assessment",
                 "focus": "Assess the case findings and plausible clinical interpretations"},
                {"role": "clinical epidemiologist", "expertise": "Clinical evidence and study interpretation",
                 "focus": "Assess evidence applicability, uncertainty, and limitations"},
                {"role": "pharmacology specialist", "expertise": "Clinical pharmacology and medication safety",
                 "focus": "Assess relevant drug indications, contraindications, and risks"},
                {"role": "general medicine specialist", "expertise": "Integrated clinical assessment",
                 "focus": "Assess overall clinical context and decision-relevant risks"}]}
        elif task == "novelty":
            candidate = " ".join(payload["candidate"].lower().split())
            known = {" ".join(x.lower().split()) for x in payload["existing"]}
            content = {"relevant": True, "novel": candidate not in known,
                       "new_claim_or_condition": candidate not in known}
        else:
            labels = list(payload["question"]["options"])
            seed = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).digest()
            chosen = labels[seed[0] % len(labels)]
            rest = 0.3 / (len(labels) - 1)
            probs = {k: (0.7 if k == chosen else rest) for k in labels}
            cites = [x["chunk_id"] for x in (payload.get("evidence", []) + payload.get("additional_evidence", []))[:1]]
            content = {"answer": chosen, "probabilities": probs, "citations": cites,
                       "claims": [{"claim": "Fixture claim " + chosen, "answer": chosen,
                                   "citation_ids": cites, "polarity": "support", "conditions": ""}],
                       "opinion": "Mock output for software testing only.",
                       "unexplained_contradiction": False, "missing_distinction": False}
        return ModelResult(content, {"fixture": True, "content": content}, {"total_tokens": 0}, payload)


class OpenAICompatibleModel(Model):
    """调用兼容 Chat Completions 的服务，并保存实际请求参数。"""
    def __init__(self, name: str, base_url: str, api_key_env: str, timeout: int = 120,
                 answer_temperature: float = 0.3, max_tokens: int = 800,
                 disable_thinking: bool = False, *, thinking_format: str = "deepseek"):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.answer_temperature = answer_temperature
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self.thinking_format = thinking_format

    def complete(self, payload: dict[str, Any]) -> ModelResult:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"Missing environment variable {self.api_key_env}")
        task = payload["task"]
        if task == "preparation":
            # 准备任务自带短提示词，不改变答题团队的提示词。
            system = payload["instruction"]
        elif task in {"answer", "review", "host", "repair"}:
            system = response_system(payload)
        elif task == "recruit":
            system = RECRUIT
        else:
            system = ("Return exactly one JSON object. For semantic return "
                      "{\"relation\": one of equivalent, complementary, contradictory, condition_different, unknown}. "
                      "Equivalent requires "
                      "the same medical proposition, rationale, population, conditions and polarity, even "
                      "when wording or language differs. For semantic_batch return "
                      "{\"relations\":[one relation label per input pair in the same order]}. "
                      "Uncertain pairs are unknown. For novelty return "
                      "{\"relevant\":boolean,\"novel\":boolean,\"new_claim_or_condition\":boolean}; "
                      "the last flag is true only for a distinct relevant claim or condition. "
                      "For queries return {\"queries\":[zero to two strings]}. Use only supplied material.")
        request_body = {"model": self.name,
                        "temperature": 0 if payload["task"] in {"semantic", "semantic_batch", "novelty", "recruit", "queries"} else self.answer_temperature,
                        "max_tokens": self.max_tokens,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}
        if self.disable_thinking:
            if self.thinking_format == "chat_template":
                request_body["chat_template_kwargs"] = {"thinking": False}
            else:
                request_body["thinking"] = {"type": "disabled"}
        url = self.base_url + "/chat/completions"
        raw = self._post_json(url, request_body, key)
        try:
            content = json.loads(raw["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ModelResponseError("Model did not return valid JSON", raw, request_body) from exc
        if not isinstance(content, dict):
            raise ModelResponseError("Model JSON must be an object", raw, request_body)
        return ModelResult(content, raw, raw.get("usage") or {}, request_body)

    def _post_json(self, url: str, request_body: dict[str, Any], key: str) -> dict[str, Any]:
        request = urllib.request.Request(url, data=json.dumps(request_body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class SchoolDeepSeekModel(OpenAICompatibleModel):
    """按校内 IP 连接，使用学校域名完成 TLS 验证。"""
    def _post_json(self, url: str, request_body: dict[str, Any], key: str) -> dict[str, Any]:
        if os.name == "nt":
            # Windows 自带的 curl 使用 Schannel 和系统证书吊销检查。
            curl = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe")
            status_check = ["--ssl-no-revoke"] if os.environ.get("SCHOOL_SKIP_CERT_REVOCATION") == "1" else []
        else:
            curl = "curl"
            status_check = ["--cert-status"]
        args = [curl, "--disable", "--silent", "--show-error", "--noproxy", "*", "--proto", "=https",
                "--resolve", f"{SCHOOL_API_HOST}:443:{SCHOOL_API_IP}", "--max-time", str(self.timeout),
                "--write-out", "\n%{http_code}", "--config", "-", *status_check, url]
        # 认证头只通过标准输入传递，避免出现在命令行或模型日志中。
        config = ("header = " + json.dumps("Authorization: Bearer " + key) + "\n"
                  'header = "Content-Type: application/json"\n'
                  "data-binary = " + json.dumps(json.dumps(request_body)) + "\n")
        result = subprocess.run(args, input=config.encode("utf-8"), capture_output=True)
        if result.returncode:
            detail = result.stderr.decode(errors="replace").strip().replace(key, "[REDACTED]")
            raise urllib.error.URLError(detail or f"School HTTPS request failed (curl {result.returncode})")
        body, _, code = result.stdout.rpartition(b"\n")
        status = int(code)
        if not 200 <= status < 300:
            raise urllib.error.HTTPError(url, status, "School API request failed", None, None)
        return json.loads(body)


def create_model(backend: str, model_name: str | None = None) -> Model:
    if backend == "mock":
        return MockModel()
    if backend == "school":
        return SchoolDeepSeekModel(model_name or "deepseek-v4-pro",
                                   f"https://{SCHOOL_API_HOST}/v1", "SCHOOL_API_KEY",
                                   answer_temperature=float(os.environ.get("MDT_ANSWER_TEMPERATURE", "0.3")),
                                   max_tokens=int(os.environ.get("MDT_MAX_OUTPUT_TOKENS", "800")),
                                   disable_thinking=True, thinking_format="chat_template")
    if backend == "deepseek":
        return OpenAICompatibleModel(model_name or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
                                     os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                                     "DEEPSEEK_API_KEY",
                                     answer_temperature=float(os.environ.get("MDT_ANSWER_TEMPERATURE", "0.3")),
                                     max_tokens=int(os.environ.get("MDT_MAX_OUTPUT_TOKENS", "800")),
                                     disable_thinking=True)
    if backend == "qwen":
        return OpenAICompatibleModel(model_name or os.environ.get("QWEN_MODEL", "qwen-plus"),
                                     os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
                                     "QWEN_API_KEY",
                                     answer_temperature=float(os.environ.get("MDT_ANSWER_TEMPERATURE", "0.3")),
                                     max_tokens=int(os.environ.get("MDT_MAX_OUTPUT_TOKENS", "800")))
    raise ValueError(f"Unknown model backend {backend}")
