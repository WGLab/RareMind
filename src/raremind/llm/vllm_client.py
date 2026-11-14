"""vLLM text client wrapper with Qwen3 thinking-mode support.

Mirrors the original rare_dx_mcp/llm/vllm_client.py design but trims the long
capability-detection table to the parts RareMind uses. If vllm is not
installed (e.g., running only extraction via HF), the client lazily defers
import errors until a chat call is made.
"""
from __future__ import annotations

import json
import logging
import re
from copy import copy
from typing import Any, Dict, List, Union
from tqdm import tqdm
import orjson

logger = logging.getLogger(__name__)


CONTEXT_TRUNCATION_MARKER = (
    "\n\n[... INPUT TRUNCATED TO FIT MODEL CONTEXT; "
    "BEGINNING AND END RETAINED ...]\n\n"
)


def clean_output(text: str, task: str = "running") -> str:
    """Normalize LLM output to a clean string, stripping <think> and fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    if task != "extraction":
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return m.group(0).strip()
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            return m.group(0).strip()
        return text.strip()

    # extraction path: try to parse directly
    s = text
    for loader in (orjson.loads, json.loads):
        try:
            return loader(s)
        except Exception:
            pass

    for br in (("[", "]"), ("{", "}")):
        start = s.find(br[0])
        end = s.rfind(br[1]) + 1
        if start != -1 and end > start:
            for loader in (orjson.loads, json.loads):
                try:
                    return loader(s[start:end])
                except Exception:
                    pass

    return {"raw": text}


class VllmClient:
    """Text-only vLLM client for Qwen3-style models.

    Supports enable_thinking template flag; falls back to thinking_budget=0 when
    the template supports it, to avoid stalled <think> blocks.
    """

    def __init__(
        self,
        model_path: str,
        temperature: float = 0.2,
        max_tokens: int = 10000,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_batch_size: int = 256,
        enable_thinking: bool = False,
    ):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.model_path = model_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_batch_size = max_batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)

        # Detect thinking support from chat template source
        template_src = getattr(self.tokenizer, "chat_template", "") or ""
        self._supports_thinking = "enable_thinking" in template_src
        self._supports_thinking_budget = "thinking_budget" in template_src
        self._thinking_enabled = enable_thinking and self._supports_thinking

        self._template_extra: Dict[str, Any] = {}
        if self._supports_thinking:
            self._template_extra["enable_thinking"] = self._thinking_enabled
            if self._supports_thinking_budget and not self._thinking_enabled:
                self._template_extra["thinking_budget"] = 0

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=False,
            dtype="auto",
        )

        # Read the effective context configured by vLLM rather than trusting
        # tokenizer.model_max_length, which is often an enormous sentinel.
        self.max_model_len = self._resolve_max_model_len()
        self.context_safety_margin = 64
        self.minimum_output_tokens = min(512, max_tokens)

        self.sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            skip_special_tokens=True,
            stop_token_ids=self._resolve_stop_token_ids(),
        )

    def _resolve_stop_token_ids(self) -> List[int]:
        candidates = [
            "<|im_end|>", "<eos>", "</s>", "<|eot_id|>",
            "<end_of_turn>", "<|endoftext|>",
        ]
        stop_ids: List[int] = []
        for tok in candidates:
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if tid is not None and tid != self.tokenizer.unk_token_id:
                stop_ids.append(tid)
        return stop_ids

    def _resolve_max_model_len(self) -> int | None:
        """Return vLLM's effective model context length when available."""
        candidates = [
            getattr(getattr(self.llm, "llm_engine", None), "model_config", None),
            getattr(getattr(self.llm, "engine", None), "model_config", None),
            getattr(self.llm, "model_config", None),
        ]
        for config in candidates:
            value = getattr(config, "max_model_len", None)
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        return None

    def _token_ids(self, text: str) -> List[int]:
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return list(encoded)

    def _fit_user_to_context(self, system: str, user: str) -> tuple[str, Dict[str, Any]]:
        """Explicitly shorten only overlong user input, preserving both ends.

        Stage 1 notes can exceed the model context after extraction instructions
        and sentence-level context flags are added. vLLM otherwise raises before
        generation. Normal prompts are returned byte-for-byte unchanged. For an
        prompt under context pressure, the output allowance is reduced first so
        the complete input is retained. Only when fewer than the minimum safe
        output tokens remain are the beginning and end of the user message kept
        with an explicit truncation marker.
        """
        prompt = self._build_prompt(system, user)
        original_prompt_tokens = len(self._token_ids(prompt))
        if not self.max_model_len:
            return user, {
                "truncated": False,
                "original_prompt_tokens": original_prompt_tokens,
                "final_prompt_tokens": original_prompt_tokens,
            }

        available_output = (
            int(self.max_model_len)
            - original_prompt_tokens
            - self.context_safety_margin
        )
        minimum_output = min(
            int(self.max_tokens),
            int(getattr(self, "minimum_output_tokens", 512)),
        )
        if available_output >= minimum_output:
            effective_output = min(int(self.max_tokens), available_output)
            if effective_output < int(self.max_tokens):
                logger.warning(
                    "Reduced LLM output allowance from %d to %d tokens to retain "
                    "the complete %d-token input (context=%d, safety_margin=%d)",
                    self.max_tokens,
                    effective_output,
                    original_prompt_tokens,
                    self.max_model_len,
                    self.context_safety_margin,
                )
            return user, {
                "truncated": False,
                "original_prompt_tokens": original_prompt_tokens,
                "final_prompt_tokens": original_prompt_tokens,
                "effective_max_tokens": effective_output,
            }

        prompt_limit = max(
            1,
            int(self.max_model_len) - minimum_output - self.context_safety_margin,
        )

        empty_prompt_tokens = len(self._token_ids(self._build_prompt(system, "")))
        marker_ids = self._token_ids(CONTEXT_TRUNCATION_MARKER)
        user_ids = self._token_ids(user)
        keep = max(2, prompt_limit - empty_prompt_tokens - len(marker_ids) - 8)
        head_count = max(1, keep // 2)
        tail_count = max(1, keep - head_count)

        fitted = (
            self.tokenizer.decode(user_ids[:head_count], skip_special_tokens=True)
            + CONTEXT_TRUNCATION_MARKER
            + self.tokenizer.decode(user_ids[-tail_count:], skip_special_tokens=True)
        )
        final_prompt_tokens = len(self._token_ids(self._build_prompt(system, fitted)))

        # Tokenization after decode can vary slightly. Reduce the retained ends
        # until the rendered chat prompt is safely within the target.
        while final_prompt_tokens > prompt_limit and keep > 2:
            overflow = final_prompt_tokens - prompt_limit
            keep = max(2, keep - overflow - 8)
            head_count = max(1, keep // 2)
            tail_count = max(1, keep - head_count)
            fitted = (
                self.tokenizer.decode(user_ids[:head_count], skip_special_tokens=True)
                + CONTEXT_TRUNCATION_MARKER
                + self.tokenizer.decode(user_ids[-tail_count:], skip_special_tokens=True)
            )
            final_prompt_tokens = len(self._token_ids(self._build_prompt(system, fitted)))

        logger.warning(
            "Truncated overlong LLM input from %d to %d prompt tokens "
            "(context=%d, reserved_output=%d, safety_margin=%d)",
            original_prompt_tokens,
            final_prompt_tokens,
            self.max_model_len,
            minimum_output,
            self.context_safety_margin,
        )
        return fitted, {
            "truncated": True,
            "original_prompt_tokens": original_prompt_tokens,
            "final_prompt_tokens": final_prompt_tokens,
            "effective_max_tokens": minimum_output,
        }

    def _sampling_params_with_limit(self, max_tokens: int):
        params = copy(self.sampling_params)
        params.max_tokens = int(max_tokens)
        return params

    def _build_prompt(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **self._template_extra,
        )

    def chat(self, system: str, user: str, task: str = "running") -> Any:
        fitted_user, audit = self._fit_user_to_context(system, user)
        prompt = self._build_prompt(system, fitted_user)
        sampling = self._sampling_params_with_limit(
            audit.get("effective_max_tokens", self.max_tokens)
        )
        outputs = self.llm.generate([prompt], sampling, use_tqdm=False)
        return clean_output(outputs[0].outputs[0].text, task=task)

    def chat_batch(
        self,
        system: str,
        users: List[str],
        max_batch_size: int | None = None,
        task: str = "running",
    ) -> List[Any]:
        cap = max_batch_size or self.max_batch_size
        results: List[Any] = []

        for i in tqdm(range(0, len(users), cap)):
            chunk = users[i : i + cap]
            fitted_and_audits = [self._fit_user_to_context(system, u) for u in chunk]
            prompts = [self._build_prompt(system, item[0]) for item in fitted_and_audits]
            sampling = [
                self._sampling_params_with_limit(
                    item[1].get("effective_max_tokens", self.max_tokens)
                )
                for item in fitted_and_audits
            ]
            outs = self.llm.generate(prompts, sampling, use_tqdm=False)
            for o in outs:
                results.append(clean_output(o.outputs[0].text, task=task))

        return results
