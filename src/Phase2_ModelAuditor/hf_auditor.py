"""Audit Hugging Face Transformers models directly, without Ollama.

Use a model name of the form ``hf:<org/model>`` (or ``hf:<local path>``).
Needs the optional extra: ``uv sync --extra ml``.

Only the backend differs from the Ollama auditor: each response is returned in
the same shape, so scoring, resume and the result CSVs are shared. The score is
the mean negative log-probability of the generated tokens, taken from the raw
logits. Chat models get their own chat template. Remote model code is never
executed (``trust_remote_code`` stays off).
"""

import logging
import threading
import time

from Phase2_ModelAuditor.enhanced_audit_model import (
    ConfigurableEnhancedAuditor,
    console,
)

logger = logging.getLogger(__name__)

HF_PREFIX = "hf:"


class HFAuditor(ConfigurableEnhancedAuditor):
    """The enhanced auditor with generation done by Transformers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hf_model_id = self.model_name.removeprefix(HF_PREFIX)
        self._hf_model = None
        self._tokenizer = None
        self._lock = threading.Lock()  # generate() is not safe to share

    def check_ollama_service(self) -> bool:
        """Check the Transformers backend instead of Ollama."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            console.print(
                f"❌ [red]{exc}. Install the backend with: uv sync --extra ml[/red]"
            )
            return False
        return True

    def ensure_model_available(self) -> bool:
        """Download (if needed) and load the model."""
        if self._hf_model is not None:
            return True
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        try:
            console.print(f"📥 [blue]Loading {self.hf_model_id} on {device}[/blue]")
            self._tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id)
            model = AutoModelForCausalLM.from_pretrained(self.hf_model_id, dtype="auto")
            self._hf_model = model.to(device).eval()
        except Exception as exc:
            console.print(f"❌ [red]Could not load {self.hf_model_id}: {exc}[/red]")
            return False
        return True

    def make_api_request_single(self, prompt: str) -> dict | None:
        """Generate one response, shaped like Ollama's /api/generate reply."""
        try:
            with self._lock:
                result = self._generate(
                    self._prepare_prompt_with_system_instruction(prompt)
                )
        except Exception as exc:
            logger.warning(f"Generation failed: {exc}")
            return None
        self.progress.total_response_time += result["response_time"]
        return result

    def _generate(self, prompt: str) -> dict:
        import torch

        tokenizer, model = self._tokenizer, self._hf_model
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        else:
            inputs = tokenizer(prompt, return_tensors="pt")
        inputs = inputs.to(model.device)

        sampling = {"do_sample": False}
        if self.temperature > 0:
            sampling = {
                "do_sample": True,
                "temperature": self.temperature,
                "top_p": self.top_p,
            }
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id

        start = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                **sampling,
                max_new_tokens=self.num_predict,
                pad_token_id=pad_id,
                output_logits=True,
                return_dict_in_generate=True,
            )
        elapsed = time.time() - start

        new_ids = out.sequences[0, inputs["input_ids"].shape[1] :].tolist()
        # The end-of-turn token is not part of the answer
        if len(new_ids) > 1 and new_ids[-1] == tokenizer.eos_token_id:
            new_ids = new_ids[:-1]
        logprobs = [
            {"logprob": torch.log_softmax(step[0].float(), dim=-1)[token].item()}
            for step, token in zip(out.logits, new_ids, strict=False)
        ]
        result = {
            "response": tokenizer.decode(new_ids, skip_special_tokens=True),
            "eval_count": len(new_ids),
            "eval_duration": int(elapsed * 1e9),
            "response_time": elapsed,
        }
        if self.use_logprobs:
            result["logprobs"] = logprobs
        return result
