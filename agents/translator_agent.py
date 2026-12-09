"""
1차 번역 Agent (EXAONE4.5-33B).
현재 발화 + 과거 발화(최대 5개, 텍스트만)를 컨텍스트로 사용해 원문 -> 번역 언어 (config.SOURCE_LANG -> TARGET_LANG) 번역.
"""

from typing import List

import config
import content
import languages
import models
from data_loader import split_turns

# 한 행에 여러 화자 턴이 있을 때만 붙이는 지시 (단일 화자 행에 대시가 생기지 않도록 시스템 프롬프트에는 넣지 않음)
MULTI_TURN_NOTE = (
    "\n\n[Note] The current line contains several speakers' turns, each starting with '-'. "
    "Translate each turn and keep exactly one '-' at the start of each turn, in the same order "
    "(e.g. [[multi_turn_example]])."
)

# SYSTEM_PROMPT = (
#     "You are a professional subtitle translator for [[work]]. "
#     f"Translate the ONLY the CURRENT line from {config.SOURCE_LANG} to {config.TARGET_LANG}. "
#     "Use the previous lines only as conversational context; do not translate them. "
#     "Keep the tone natural and colloquial, matching how Korean subtitles for a sitcom read. "
#     "Output ONLY the translated line, with no explanation, quotes, or extra text."
# )

_PRONOUN_EG = f" such as {languages.TARGET.pronoun_example}" if languages.TARGET.pronoun_example else ""

SYSTEM_PROMPT = (
    "You are a professional subtitle translator for [[work]]. "
    f"Translate ONLY the CURRENT line from {config.SOURCE_LANG} to {config.TARGET_LANG}. "
    "First, analyze the previous lines to understand the conversational context, "
    "including the ongoing situation, tone, speaker intent, and interpersonal dynamics. "
    "Based on this context, interpret the intended meaning and nuance of the CURRENT line "
    "rather than translating it literally or in isolation. "
    "Then produce a natural and colloquial translation that conveys the contextually appropriate meaning "
    f"and matches the style of {config.TARGET_LANG} [[genre]] subtitles. "
    "Resolve pronouns (he/she/they) and forms of address to the person they refer to in the previous lines, "
    f"and use the natural {config.TARGET_LANG} expression for that person (e.g. a kinship term or name) "
    f"instead of a generic pronoun{_PRONOUN_EG}; omit the pronoun if {config.TARGET_LANG} would naturally drop it. "
    "If a reviewer's feedback on a previous attempt is given, fix the problems it points out. "
    "Do not translate the previous lines. "
    "Output ONLY a valid JSON object in the following format: "
    '{"context_analysis": "brief analysis of the conversational context and intended meaning", '
    '"translation": "translated CURRENT line"}'
)

MULTI_TURN_NOTE = content.fill(MULTI_TURN_NOTE)
SYSTEM_PROMPT = content.fill(SYSTEM_PROMPT)


def translate(
    current_text: str,
    context_prev: List[str],
    prev_attempt: str = None,
    reviewer_feedback: str = None,
) -> dict:
    context_block = "\n".join(f"- {c}" for c in context_prev) if context_prev else "(no previous context)"
    user_prompt = (
        f"[Previous lines - context only]\n{context_block}\n\n"
        f"[Current line to translate]\n{current_text}"
    )
    if len(split_turns(current_text)) > 1:
        user_prompt += MULTI_TURN_NOTE
    if reviewer_feedback:
        user_prompt += (
            f"\n\n[Previous attempt - rejected by reviewer]\n{prev_attempt}\n"
            f"[Reviewer feedback]\n{reviewer_feedback}"
        )
    result = models.generate_json(SYSTEM_PROMPT, user_prompt, max_new_tokens=300)

    if "_raw" in result:
        # 파싱 실패 시 안전하게 원문 텍스트를 번역으로 사용
        return {"context_analysis": "", "translation": result["_raw"].strip().strip('"'), "_raw": result["_raw"]}

    result.setdefault("context_analysis", "")
    result.setdefault("translation", "")
    if not result["translation"]:
        result["translation"] = current_text
    return result
