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
        # models with a thinking header emit control tokens first, so the answer sits a few positions in
        self.num_predict = 24 if "inkling" in model else 4

    def score(self, prompt: str) -> dict:
        d = _post(f"{self.url}/api/chat", {
            "model": self.model, "stream": False, "think": False, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": self.seed, "num_predict": self.num_predict},
        })
        lps = d.get("logprobs") or []
        py = pn = 0.0
        # first position that carries any yes/no mass; for ordinary models that is position 0
        for pos in lps:
            for alt in pos.get("top_logprobs", []):
                t, p = _norm(alt["token"]), math.exp(alt["logprob"])
                if t == "yes":
                    py += p
                elif t == "no":
                    pn += p
            if py + pn > 0:
                break
        text = d.get("message", {}).get("content", "")
        if py + pn == 0:
            return {"p_yes": None, "mass": 0.0, "text": text}
        return {"p_yes": py / (py + pn), "mass": py + pn, "text": text}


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
    return {"chat_logprob": ChatLogprobBackend, "systemone": SystemOneBackend}[kind](model, url, seed=seed)


def model_info(model: str, url: str | None = None) -> dict:
    url = url or base_url()
    ver = requests.get(f"{url}/api/version", timeout=30).json().get("version")
    tags = requests.get(f"{url}/api/tags", timeout=30).json().get("models", [])
    m = next((t for t in tags if t["name"] in (model, f"{model}:latest") or t["model"] in (model, f"{model}:latest")), {})
    return {"model": model, "digest": m.get("digest"), "size": m.get("size"), "ollama_version": ver,
            "details": m.get("details", {})}
