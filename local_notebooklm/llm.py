"""Local LLM inference wrapper using llama-cpp-python with CUDA offload."""

from __future__ import annotations

import logging
import re
from typing import Any, Generator, Optional
from pathlib import Path
from pydantic import BaseModel, Field

from local_notebooklm.config import config

logger = logging.getLogger("local_notebooklm.llm")


class LLMResponse(BaseModel):
    """Structured response from LLM containing thought reasoning and content."""

    thought: str = Field(
        default="",
        description="Reasoning trace or chain-of-thought enclosed in <think> tags.",
    )
    content: str = Field(
        default="",
        description="Final synthesized response content.",
    )
    raw_text: str = Field(
        default="",
        description="Complete raw output from model.",
    )
    finish_reason: Optional[str] = Field(
        default=None,
        description="Reason generation terminated.",
    )


class LocalLLM:
    """Singleton wrapper for local GGUF model execution via llama-cpp-python."""

    _instance: Optional[LocalLLM] = None

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path or config.model_path
        self._llm: Any = None

    @classmethod
    def get_instance(cls, model_path: Optional[Path] = None) -> LocalLLM:
        """Get or initialize the singleton LocalLLM instance."""
        if cls._instance is None:
            cls._instance = cls(model_path=model_path)
        return cls._instance

    def _ensure_loaded(self) -> None:
        """Load model into memory and offload layers to GPU if available."""
        if self._llm is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at: {self.model_path.resolve()}"
            )

        try:
            from llama_cpp import Llama

            logger.info(
                "Loading GGUF model from %s (n_gpu_layers=%d, n_ctx=%d)",
                self.model_path,
                config.n_gpu_layers,
                config.n_ctx,
            )
            self._llm = Llama(
                model_path=str(self.model_path),
                n_gpu_layers=config.n_gpu_layers,
                n_ctx=config.n_ctx,
                n_threads=config.n_threads,
                verbose=False,
            )
            logger.info("Local model successfully loaded on GPU/CPU.")
        except Exception as exc:
            logger.error("Failed to initialize Llama model: %s", exc)
            raise RuntimeError(f"Could not load local LLM: {exc}") from exc

    def format_prompt(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        """Format chat messages using a ChatML-style template (<|im_start|>/<|im_end|>)."""
        parts: list[str] = []

        sys_msg = system_prompt or (
            "You are an expert AI assistant specialized in Agentic Document RAG. "
            "Think carefully before answering and provide clear, accurate responses."
        )
        parts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>")

        if chat_history:
            for turn in chat_history:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

        parts.append(f"<|im_start|>user\n{user_prompt}<|im_end|>")
        parts.append("<|im_start|>assistant\n")

        return "\n".join(parts)

    @staticmethod
    def parse_cot(raw_text: str) -> tuple[str, str]:
        """Extract reasoning from <think>...</think> tags and clean response content."""
        if not raw_text:
            return "", ""

        thought_parts: list[str] = []
        think_pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

        for match in think_pattern.finditer(raw_text):
            thought_parts.append(match.group(1).strip())

        # Clean thought tags from final answer
        clean_content = think_pattern.sub("", raw_text).strip()

        # Handle unmatched opening <think> tag if output was cut off
        if "<think>" in clean_content:
            idx = clean_content.find("<think>")
            trailing_thought = clean_content[idx + 7 :].strip()
            thought_parts.append(trailing_thought)
            clean_content = clean_content[:idx].strip()

        # Strip remaining special tokens
        clean_content = re.sub(
            r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>", "", clean_content
        ).strip()

        return "\n\n".join(thought_parts).strip(), clean_content

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_tokens: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Run synchronous LLM inference and parse CoT reasoning."""
        self._ensure_loaded()

        formatted = self.format_prompt(
            user_prompt=prompt,
            system_prompt=system_prompt,
            chat_history=chat_history,
        )

        stops = stop_tokens or ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]
        temp = temperature if temperature is not None else config.temperature
        max_t = max_tokens if max_tokens is not None else config.max_tokens

        output = self._llm(
            formatted,
            max_tokens=max_t,
            temperature=temp,
            stop=stops,
            echo=False,
        )

        choices = output.get("choices", [{}])
        first_choice = choices[0] if choices else {}
        raw_text = first_choice.get("text", "")
        finish_reason = first_choice.get("finish_reason", "stop")

        thought, content = self.parse_cot(raw_text)

        return LLMResponse(
            thought=thought,
            content=content,
            raw_text=raw_text,
            finish_reason=finish_reason,
        )

    def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream generated tokens while separating <think> thoughts and content."""
        self._ensure_loaded()

        formatted = self.format_prompt(
            user_prompt=prompt,
            system_prompt=system_prompt,
            chat_history=chat_history,
        )

        stops = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]
        temp = temperature if temperature is not None else config.temperature
        max_t = max_tokens if max_tokens is not None else config.max_tokens

        stream = self._llm(
            formatted,
            max_tokens=max_t,
            temperature=temp,
            stop=stops,
            stream=True,
            echo=False,
        )

        accumulated = ""
        for chunk in stream:
            token = chunk.get("choices", [{}])[0].get("text", "")
            accumulated += token
            thought, content = self.parse_cot(accumulated)
            yield {
                "token": token,
                "raw_text": accumulated,
                "thought": thought,
                "content": content,
            }
