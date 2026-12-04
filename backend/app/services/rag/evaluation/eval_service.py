from __future__ import annotations

import json
from typing import Any

import httpx
from openai import OpenAI

from app.core.config import get_settings


class RAGEvaluationService:
    """
    LLM-as-judge evaluation for RAG answers.

    Enabled only when ``ENABLE_LIVE_EVAL=true`` is set in the environment /
    .env file (controlled via ``Settings.enable_live_eval``).  When disabled
    every call returns 0.0 for all metrics so callers always get a valid dict
    back without an extra LLM call.

    Scores are returned in the **0–100** range to match the ``ChatResponse``
    schema (``faithfulness``, ``answer_relevancy``, ``precision``, ``recall``).
    """

    def __init__(self, model: str | None = None) -> None:
        settings = get_settings()
        # Single source of truth: read the flag from Settings (which loads .env)
        # instead of a bare os.getenv() that bypasses the config system.
        self.enabled = settings.enable_live_eval
        # Use the dedicated eval judge model (default: qwen/qwen3.8-27b) so
        # scoring calls don't consume the main answer-generation model's quota.
        self.model = model or settings.eval_judge_model

        api_key = settings.llm_api_key
        base_url = settings.llm_base_url

        if api_key:
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                http_client=httpx.Client(
                    timeout=httpx.Timeout(timeout=600.0, connect=5.0),
                    limits=httpx.Limits(
                        max_connections=1000, max_keepalive_connections=100
                    ),
                    follow_redirects=True,
                ),
            )
        else:
            self.client = None

    # ── Public ──────────────────────────────────────────────────────────

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        expected_answer: str | None = None,
    ) -> dict[str, float]:
        """
        Return RAG quality metrics in the 0–100 range.

        Falls back to all-zero scores when:
        - ``ENABLE_LIVE_EVAL`` is not set to ``true``
        - no LLM API key is configured
        - the LLM call fails for any reason
        """
        if not self.enabled or not self.client:
            return self._fallback_scores()

        prompt = self._build_prompt(question, answer, contexts, expected_answer)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                seed=42,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.choices[0].message.content or ""
            return self._parse_scores(content)
        except Exception:
            return self._fallback_scores()

    # ── Private helpers ──────────────────────────────────────────────────

    def _build_prompt(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        expected_answer: str | None,
    ) -> str:
        context_block = "\n\n".join(
            f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)
        )
        expected_block = (
            f"\nExpected answer: {expected_answer}" if expected_answer else ""
        )
        return (
            "You are a RAG evaluation judge. "
            "Score the answer on four dimensions and return ONLY a JSON object "
            "with these exact keys: faithfulness, answer_relevancy, precision, recall. "
            "Every score must be a decimal number between 0.0 (worst) and 1.0 (best). "
            "Do NOT include any explanation, markdown, or extra text — only the JSON.\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n"
            f"Contexts:\n{context_block}\n"
            f"{expected_block}\n\n"
            "Scoring criteria:\n"
            "- faithfulness: fraction of answer claims that are supported by the contexts (0=none, 1=all).\n"
            "- answer_relevancy: how directly the answer addresses the question (0=irrelevant, 1=fully relevant).\n"
            "- precision: fraction of retrieved contexts that are actually useful for the answer.\n"
            "- recall: fraction of the expected answer content that is covered by the retrieved contexts "
            "(use 1.0 when no expected answer is provided).\n\n"
            'Example output: {"faithfulness": 0.9, "answer_relevancy": 0.85, "precision": 0.8, "recall": 0.75}'
        )

    def _parse_scores(self, content: str) -> dict[str, float]:
        try:
            parsed = self._extract_json(content)

            def to_0_100(key: str) -> float:
                val = float(parsed.get(key, 0.0))
                # Clamp to [0, 1] then scale to [0, 100]
                val = max(0.0, min(1.0, val))
                return round(val * 100.0, 2)

            return {
                "faithfulness": to_0_100("faithfulness"),
                "answer_relevancy": to_0_100("answer_relevancy"),
                "precision": to_0_100("precision"),
                "recall": to_0_100("recall"),
            }
        except Exception:
            return self._fallback_scores()

    def _extract_json(self, content: str) -> dict[str, Any]:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in LLM response")
        return json.loads(content[start : end + 1])

    def _fallback_scores(self) -> dict[str, float]:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }
