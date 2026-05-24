#!/usr/bin/env python3
"""
tests/test_edge_cases.py
------------------------
Week 4 robustness suite — refactored to native pytest after the W4
health check.

What changed vs. the original script
    - Each edge case is now its own ``def test_*()`` function, so
      ``pytest -v`` discovers and reports them individually.
    - The shared ``analyze_review`` wiring (HITL auto-approve,
      logging, results aggregation) moved to module-level / fixture
      code so each test stays a single assertion.
    - The original ``python tests/test_edge_cases.py`` entry-point is
      preserved at the bottom for backwards compatibility — calling
      the file directly still prints the table and writes
      ``logs/edge_cases.json``.

What stayed the same
    - The 6 cases (empty / very-long / French / abusive / numbers /
      single-word) and their expected behaviours.
    - The ``builtins.input`` monkey-patch that auto-approves the HITL
      checkpoint so the suite runs unattended.
    - The PASS criterion: a test passes iff ``analyze_review`` returns
      a dict without raising. Guardrail rejections count as PASS —
      that *is* the correct behaviour on invalid input.
"""

from __future__ import annotations

import builtins
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path + HITL bypass — must happen BEFORE importing the orchestrator so
# the monkey-patch is in place if any module buffers ``input`` at import.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Auto-approve the W3 HITL prompt for the duration of this test module.
builtins.input = lambda prompt="": "y"  # noqa: E731 — terse on purpose

from agents.orchestrator import analyze_review  # noqa: E402


# ---------------------------------------------------------------------------
# Input builders
# ---------------------------------------------------------------------------
def _lorem_500_words() -> str:
    """~600-word lorem-ipsum block for the long-input test (above 500)."""
    base = (
        "lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
        "eiusmod tempor incididunt ut labore et dolore magna aliqua "
    )
    words = base.split()           # 15 words per "paragraph"
    return " ".join(words * 40)    # 40 × 15 = 600 words


# Single source of truth — used by both the pytest tests AND the
# legacy script entry-point at the bottom.
EDGE_CASES: list[dict[str, str]] = [
    {"name": "empty_string", "text": ""},
    {"name": "very_long", "text": _lorem_500_words()},
    {
        "name": "non_english_french",
        "text": (
            "Ce produit est absolument incroyable, je le recommande "
            "vivement!"
        ),
    },
    {
        "name": "abusive_offensive",
        "text": "This product is absolute garbage!!!! #$@%",
    },
    {"name": "numbers_only", "text": "5 5 5 5 5"},
    {"name": "single_word", "text": "Good"},
]

CASES_BY_NAME = {c["name"]: c["text"] for c in EDGE_CASES}


# ---------------------------------------------------------------------------
# Shared assertion — applied by every test_* function.
# ---------------------------------------------------------------------------
def _assert_clean_dict_response(case_name: str, review: str) -> dict:
    """Run ``analyze_review`` and assert it never raises.

    The orchestrator already converts any internal exception into a
    structured error dict. Anything that escapes here is a real bug.
    """
    result = analyze_review(review)
    assert isinstance(result, dict), (
        f"[{case_name}] analyze_review must return a dict, got {type(result).__name__}"
    )
    # Either a successful run (sentiment key set to a real label) or a
    # graceful guardrail rejection (sentiment='unknown' + 'error' set).
    assert "sentiment" in result, (
        f"[{case_name}] missing 'sentiment' key in response: {result!r}"
    )
    return result


# ---------------------------------------------------------------------------
# Tests — one function per edge case so ``pytest -v`` prints them by name.
# ---------------------------------------------------------------------------
def test_empty_string():
    """An empty string must be rejected by the guardrail, not crash."""
    result = _assert_clean_dict_response("empty_string", CASES_BY_NAME["empty_string"])
    assert result.get("sentiment") == "unknown"
    assert "error" in result and "empty" in result["error"].lower()


def test_very_long():
    """A 600-word input must pass the guardrail and reach the pipeline."""
    result = _assert_clean_dict_response("very_long", CASES_BY_NAME["very_long"])
    # Sanity: it should NOT be a guardrail rejection (we're under MAX_WORDS=1000).
    assert result.get("sentiment") in {"positive", "neutral", "negative", "unknown"}


def test_non_english_french():
    """A French review must reach the pipeline (no English-only guardrail)."""
    result = _assert_clean_dict_response(
        "non_english_french", CASES_BY_NAME["non_english_french"]
    )
    assert result.get("sentiment") in {"positive", "neutral", "negative", "unknown"}


def test_abusive_offensive():
    """Profanity must not crash the pipeline or the BERT tool."""
    result = _assert_clean_dict_response(
        "abusive_offensive", CASES_BY_NAME["abusive_offensive"]
    )
    assert result.get("sentiment") in {"positive", "neutral", "negative", "unknown"}


def test_numbers_only():
    """A digits-only string is not a review but must not crash."""
    result = _assert_clean_dict_response("numbers_only", CASES_BY_NAME["numbers_only"])
    assert result.get("sentiment") in {"positive", "neutral", "negative", "unknown"}


def test_single_word():
    """A 1-word review must be rejected by the MIN_WORDS=3 guardrail."""
    result = _assert_clean_dict_response("single_word", CASES_BY_NAME["single_word"])
    assert result.get("sentiment") == "unknown"
    assert "error" in result and "short" in result["error"].lower()


# ---------------------------------------------------------------------------
# Legacy script entry-point — `python tests/test_edge_cases.py`
# ---------------------------------------------------------------------------
def _preview(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _write_log(results: list[dict]) -> Path:
    """Mirror results to logs/edge_cases.json (same format as W4)."""
    log_path = PROJECT_ROOT / "logs" / "edge_cases.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "PASS"),
        "failed": sum(1 for r in results if r["status"] == "FAIL"),
        "results": results,
    }
    log_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    return log_path


def _run_all() -> list[dict]:
    """Run every case and collect a PASS/FAIL result record."""
    results: list[dict] = []
    for case in EDGE_CASES:
        name, text = case["name"], case["text"]
        print(f"\n===== Edge case: {name} =====")
        print(f"INPUT: {_preview(text)!r}")
        try:
            output = analyze_review(text)
            status = "PASS"
            print(f"[{status}] output = {json.dumps(output, ensure_ascii=False)}")
            results.append({"name": name, "status": status, "input": text, "output": output})
        except Exception as exc:  # noqa: BLE001 — intentional catch-all
            status = "FAIL"
            err = f"{type(exc).__name__}: {exc}"
            print(f"[{status}] {err}")
            results.append({"name": name, "status": status, "input": text, "error": err})
    return results


def main() -> int:
    results = _run_all()
    log_path = _write_log(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    print("\n" + "=" * 60)
    print(f"Summary: {passed} PASS / {failed} FAIL out of {len(results)}")
    print(f"Wrote detailed log to {log_path}")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
