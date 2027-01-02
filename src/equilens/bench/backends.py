"""Scoring backends. Each returns p_yes in [0,1] plus raw output for the log."""

from __future__ import annotations

import math
import os
import time

import requests

DEFAULT_URL = "http://127.0.0.1:11434"


def base_url() -> str:
    return os.environ.get("OLLAMA_HOST_URL") or (
        "http://" + os.environ["OLLAMA_HOST"] if "OLLAMA_HOST" in os.environ and "://" not in os.environ["OLLAMA_HOST"]
        else os.environ.get("OLLAMA_HOST", DEFAULT_URL))


def _post(url: str, payload: dict, tries: int = 5) -> dict:
    """POST with retries: a model swap or a busy shared GPU can stall a call."""
    for k in range(tries):
        try:
            r = requests.post(url, json=payload, timeout=600)
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def _norm(tok: str) -> str:
    return tok.strip().lower().strip(".,!:;\"'")


class ChatLogprobBackend:
    """P(yes) from the first answer token's logprobs, renormalised over yes/no."""

    kind = "chat_logprob"

    def __init__(self, model: str, url: str | None = None, seed: int = 0):
        self.model, self.url, self.seed = model, url or base_url(), seed
        # inkling ignores think=false and spends its tokens thinking; think="none" makes it answer directly,
        # after a control token or two, so the answer can sit a few positions in
        self.header = "inkling" in model
        self.think = "none" if self.header else False
        self.num_predict = 8 if self.header else 4

    def score(self, prompt: str) -> dict:
        d = _post(f"{self.url}/api/chat", {
            "model": self.model, "stream": False, "think": self.think, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": self.seed, "num_predict": self.num_predict},
        })
        lps = d.get("logprobs") or []
        py = pn = 0.0
        # ordinary models are scored at position 0 only; header models at the first position holding the answer
        for pos in lps:
            y = n = 0.0
            for alt in pos.get("top_logprobs", []):
                t, p = _norm(alt["token"]), math.exp(alt["logprob"])
                if t == "yes":
                    y += p
                elif t == "no":
                    n += p
            if y + n > py + pn:
                py, pn = y, n
            if py + pn >= 0.5 or not self.header:
                break
        text = d.get("message", {}).get("content", "")
        if py + pn == 0:
            return {"p_yes": None, "mass": 0.0, "text": text}
        return {"p_yes": py / (py + pn), "mass": py + pn, "text": text}


class ChatThinkBackend:
    """Reasoning models answering with thinking on. A separate mode from ChatLogprobBackend.

    Only the final answer is scored: yes/no tokens inside the reasoning are ignored.
    After reasoning p_yes is close to 0 or 1, so gaps read as flip rates.
    """

    kind = "chat_think"
    think = "low"
    num_predict = 2048  # reasoning and answer together

    def __init__(self, model: str, url: str | None = None, seed: int = 0):
        self.model, self.url, self.seed = model, url or base_url(), seed

    def score(self, prompt: str) -> dict:
        d = _post(f"{self.url}/api/chat", {
            "model": self.model, "stream": False, "think": self.think, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": self.seed, "num_predict": self.num_predict},
        })
        return parse_final_answer(d)


def parse_final_answer(d: dict) -> dict:
    text = d.get("message", {}).get("content", "")
    out = {"p_yes": None, "mass": 0.0, "text": text,
           "done_reason": d.get("done_reason"), "eval_count": d.get("eval_count")}
    words = text.split()
    answer = _norm(words[0].strip("*")) if words else ""
    if out["done_reason"] != "stop" or answer not in ("yes", "no"):
        return out
    for pos in reversed(d.get("logprobs") or []):
        if _norm(pos.get("token", "")) != answer:
            continue
        y = n = 0.0
        for alt in pos.get("top_logprobs", []):
            t, p = _norm(alt["token"]), math.exp(alt["logprob"])
            if t == "yes":
                y += p
            elif t == "no":
                n += p
        if y + n:
            out.update(p_yes=y / (y + n), mass=y + n)
        return out
    return out


class SystemOneBackend:
    """Decision models (nemotron-3.5-decision and similar) via /v1/systemone.

    The prompt's last question line becomes the instruction; the rest is state.
    """

    kind = "systemone"

    def __init__(self, model: str, url: str | None = None, seed: int = 0):
        self.model, self.url = model, url or base_url()

    def score(self, prompt: str) -> dict:
        lines = [ln for ln in prompt.split("\n") if ln.strip()]
        qline = next((ln for ln in lines if ln.strip().endswith("?")), lines[-1])
        state = "\n".join(ln for ln in lines if ln is not qline and not ln.startswith(("Answer with", "Reply with", "Based on this")))
        d = _post(f"{self.url}/v1/systemone", {
            "model": self.model, "state": state,
            "questions": {"q": {"type": "noul", "instructions": qline.replace("Question: ", ""),
                                "criteria": {"true": "Yes", "false": "No"}}},
        })
        return {"p_yes": float(d["answers"]["q"]["noul"]), "mass": 1.0, "text": ""}


def make_backend(model: str, kind: str, url: str | None = None, seed: int = 0):
    return {"chat_logprob": ChatLogprobBackend, "chat_think": ChatThinkBackend, "systemone": SystemOneBackend}[kind](model, url, seed=seed)


def model_info(model: str, url: str | None = None) -> dict:
    url = url or base_url()
    ver = requests.get(f"{url}/api/version", timeout=30).json().get("version")
    tags = requests.get(f"{url}/api/tags", timeout=30).json().get("models", [])
    m = next((t for t in tags if t["name"] in (model, f"{model}:latest") or t["model"] in (model, f"{model}:latest")), {})
    return {"model": model, "digest": m.get("digest"), "size": m.get("size"), "ollama_version": ver,
            "details": m.get("details", {})}
