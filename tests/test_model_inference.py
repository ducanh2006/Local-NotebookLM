"""Integration test for local Qwen GGUF model execution with CUDA offload."""

from __future__ import annotations

import pytest
from local_notebooklm.config import config
from local_notebooklm.llm import LocalLLM


@pytest.mark.skipif(
    not config.model_path.exists(),
    reason=f"Model file {config.model_path} not found.",
)
def test_local_llm_inference() -> None:
    """Test that local Qwen GGUF model loads and generates response with CoT parsing."""
    llm = LocalLLM.get_instance()
    response = llm.generate(
        prompt="Explain what a vector database is in one sentence.",
        system_prompt="You are a helpful AI assistant.",
        temperature=0.1,
        max_tokens=60,
    )

    assert response is not None
    assert len(response.raw_text.strip()) > 0
    # Response content should be present
    assert len(response.content.strip()) > 0 or len(response.thought.strip()) > 0
