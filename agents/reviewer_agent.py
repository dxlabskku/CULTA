"""
Reviewer Agent (EXAONE4.5-33B).
현재 발화(원문) + 2차 번역 + 과거 발화(영어 원문과 기존 한국어 번역)를 보고 번역 품질을 평가.
재시도는 파이프라인(pipeline.py)에서 최대 1회로 제어.
"""

from typing import List, Optional

import config
import content
import models

SYSTEM_PROMPT = (
    f"You are a strict QA reviewer for {config.SOURCE_LANG}->{config.TARGET_LANG} subtitle translation "
    "of [[work]]. Given the source line, the translated line, and the previous lines "
    f"(with their {config.TARGET_LANG} subtitles in parentheses where available) as context only, judge whether the "
    "translation is accurate, natural, and appropriately toned for a [[genre]] subtitle. "
    "Use the previous lines to check that pronouns and forms of address refer to the right person "
    f"and use a natural {config.TARGET_LANG} expression, consistent with the previous {config.TARGET_LANG} subtitles. "
    "Output ONLY a compact JSON object:\n"
    "{\n"
    '  "pass": true/false,\n'
    '  "feedback": "short reason, a sentence or less"\n'
    "}\n"
    "Output ONLY the JSON object, nothing else."
)

SYSTEM_PROMPT = content.fill(SYSTEM_PROMPT)


def review(
    current_text: str,
    translation: str,
    context_prev: List[str] = None,
    context_prev_ko: List[Optional[str]] = None,
) -> dict:
    # context_prev_ko: context_prev와 같은 길이로 정렬된 기존 번역(없으면 None)
    if context_prev:
        lines = []
        for i, c in enumerate(context_prev):
            ko = context_prev_ko[i] if context_prev_ko and i < len(context_prev_ko) else None
            lines.append(f"- {c} ({ko})" if ko else f"- {c}")
        context_block = "\n".join(lines)
    else:
        context_block = "(no previous context)"
    user_prompt = (
        f"[Previous lines - context only]\n{context_block}\n\n"
        f"[Source line]\n{current_text}\n\n"
        f"[Translation]\n{translation}"
    )
    result = models.generate_json(SYSTEM_PROMPT, user_prompt, max_new_tokens=150)

    if "_raw" in result:
        # 파싱 실패 시 보수적으로 통과 처리 (무한 재시도 방지)
        return {"pass": True, "feedback": "parse_failed_default_pass", "_raw": result["_raw"]}

    result.setdefault("pass", True)
    result.setdefault("feedback", "")
    return result
