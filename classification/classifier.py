"""
classifier.py — LLM-powered Section Classifier
=================================================
Uses Ollama (local) with Qwen to classify text blocks into
document section categories.

Features:
- Structured output via Pydantic schema
- Robust JSON fallback parsing
- Full audit logging (raw LLM output + parsed result)
- Configurable temperature and retries
"""

import time
from typing import Any

from classification.schemas import ClassificationResult, ClassifiedBlock
from classification.prompts import (
    CLASSIFIER_SYSTEM_PROMPT,
    format_classification_prompt,
)
from utils.json_utils import safe_json_parse
from utils.logger import get_logger

log = get_logger(__name__)


class SectionClassifier:
    """
    Classify text blocks into document section categories via Ollama.

    Parameters
    ----------
    config : dict
        The ``classification`` section of ``config.yaml``.
    """

    def __init__(self, config: dict):
        self.model = config.get("llm_model", "qwen2.5vl:latest")
        self.host = config.get("ollama_host", "http://localhost:11434")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 256)
        self.max_retries = config.get("max_retries", 3)
        self.timeout = config.get("timeout", 120)
        # qwen3 uses extended thinking by default which breaks structured output
        self._disable_think = "qwen3" in self.model.lower()

        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        """Initialise the Ollama Python client."""
        try:
            import ollama
            self._client = ollama.Client(host=self.host)
            # Verify model is available
            models = self._client.list()
            model_names = [m.model for m in models.models]
            if not any(self.model in name for name in model_names):
                log.warning("Model '%s' not found in Ollama. Available: %s",
                            self.model, model_names)
            else:
                log.info("Ollama client ready — model: %s", self.model)
        except Exception:
            log.exception("Failed to initialise Ollama client at %s", self.host)
            self._client = None

    # ── Public API ──────────────────────────────────────────────────────────

    def classify_block(self,
                       text: str,
                       page: int,
                       block_id: str) -> ClassifiedBlock:
        """
        Classify a single text block.

        Returns a ``ClassifiedBlock`` with the classification result.
        If the LLM call fails after retries, returns category="irrelevant"
        with confidence=0.0.
        """
        if not text.strip():
            return self._fallback_result(page, block_id, text,
                                         reason="Empty text block")

        if len(text.strip()) < 10:
            return self._fallback_result(page, block_id, text,
                                         reason="Text too short for classification")

        prompt = format_classification_prompt(text)

        for attempt in range(1, self.max_retries + 1):
            result = self._call_llm(prompt, attempt)
            if result is not None:
                log.debug("Block %s → %s (%.2f)",
                          block_id, result.category, result.confidence)
                return ClassifiedBlock(
                    page=page,
                    block_id=block_id,
                    classification=result,
                    text=text,
                )

        log.warning("All %d attempts failed for block %s — using fallback",
                     self.max_retries, block_id)
        return self._fallback_result(page, block_id, text,
                                     reason="LLM classification failed after retries")

    def classify_blocks(self,
                        blocks: list[dict[str, Any]],
                        ) -> list[ClassifiedBlock]:
        """
        Classify a list of blocks (from ``BlockBuilder``).

        Parameters
        ----------
        blocks : list[dict]
            Each must have keys: ``text``, ``page``, ``block_id``.

        Returns
        -------
        list[ClassifiedBlock]
        """
        results = []
        total = len(blocks)
        start = time.time()

        for i, block in enumerate(blocks, 1):
            classified = self.classify_block(
                text=block["text"],
                page=block["page"],
                block_id=block["block_id"],
            )
            results.append(classified)

            if i % 10 == 0 or i == total:
                elapsed = time.time() - start
                rate = i / elapsed if elapsed > 0 else 0
                log.info("Classified %d/%d blocks (%.1f blocks/sec)",
                         i, total, rate)

        return results

    # ── Private helpers ─────────────────────────────────────────────────────

    def _call_llm(self, prompt: str, attempt: int) -> ClassificationResult | None:
        """
        Call Ollama and parse the response.

        First tries structured output (Pydantic schema).  Falls back to
        ``format='json'`` + manual parsing if that fails.

        NOTE: qwen3 uses extended thinking by default, which causes it to
        return an empty ``content`` field when ``format`` is set (the JSON
        answer ends up in the hidden ``thinking`` field instead).  We pass
        ``think=False`` in options to disable this behaviour.  A secondary
        safety net reads ``response.message.thinking`` if ``content`` is
        still empty (covers older Ollama builds that ignore the flag).
        """
        if self._client is None:
            return None

        try:
            # Try structured output first, with thinking disabled for qwen3
            extra_opts = {"think": False} if self._disable_think else {}
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                format=ClassificationResult.model_json_schema(),
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    **extra_opts,
                },
            )

            raw_content = self._extract_content(response)
            log.debug("LLM raw output (attempt %d): %s", attempt, raw_content[:400])

            # Parse and validate
            parsed = safe_json_parse(raw_content)
            if parsed is None:
                log.warning("JSON parse failed (attempt %d)", attempt)
                return None

            return ClassificationResult(**parsed)

        except Exception as e:
            log.warning("LLM call failed (attempt %d): %s", attempt, e)

            # Fallback: try without structured output schema
            try:
                extra_opts = {"think": False} if self._disable_think else {}
                response = self._client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    format="json",
                    options={
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                        **extra_opts,
                    },
                )

                raw_content = self._extract_content(response)
                log.debug("LLM fallback raw output: %s", raw_content[:400])

                parsed = safe_json_parse(raw_content)
                if parsed is None:
                    return None

                return ClassificationResult(**parsed)

            except Exception:
                log.exception("LLM fallback also failed (attempt %d)", attempt)
                return None

    @staticmethod
    def _extract_content(response) -> str:
        """
        Extract the text content from an Ollama response.

        qwen3 (with ``think`` still enabled or on older Ollama builds) may
        return an empty ``content`` field and put the answer into the
        ``thinking`` attribute instead.  This helper tries both.
        """
        content = (response.message.content or "").strip()
        if content:
            return content

        # Safety net: qwen3 thinking fallback
        thinking = getattr(response.message, "thinking", None) or ""
        if thinking.strip():
            # The thinking field sometimes contains the actual JSON answer
            # wrapped in <answer>…</answer> or bare JSON — try to extract it
            import re
            # Try <answer>...</answer>
            m = re.search(r'<answer>(.*?)</answer>', thinking, re.DOTALL)
            if m:
                return m.group(1).strip()
            # If the thinking field itself looks like JSON, use it directly
            stripped = thinking.strip()
            if stripped.startswith('{'):
                return stripped

        return content  # may be empty; caller will log the failure

    @staticmethod
    def _fallback_result(page: int,
                         block_id: str,
                         text: str,
                         reason: str) -> ClassifiedBlock:
        """Return an 'irrelevant' classification as a safe fallback."""
        return ClassifiedBlock(
            page=page,
            block_id=block_id,
            classification=ClassificationResult(
                category="irrelevant",
                confidence=0.0,
                reason=reason,
            ),
            text=text,
        )

    @property
    def is_available(self) -> bool:
        """Whether the Ollama client is connected and the model is available."""
        return self._client is not None
