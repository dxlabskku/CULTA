"""
Length Agent (EXAONE4.5-33B).
더빙 대사가 원본 발화 시간 안에 들어가지 않을 때, 의미/말투를 유지하면서 더 짧은 번역 언어 문장으로 다시 쓴다.
(자막용 번역 final_translation은 그대로 두고, 더빙 대본 dub_text만 바뀐다.)
"""

from typing import List, Optional

import config
import content
import languages
import models

SYSTEM_PROMPT = (
    f"You are a dubbing script adapter for [[work]] ({config.SOURCE_LANG}->{config.TARGET_LANG}). "
    f"The current {config.TARGET_LANG} line is too long to be spoken within the original actor's speaking time. "
    f"Rewrite it so that it has at most the given number of {languages.TARGET.unit_label}. "
    f"Keep the meaning of the source line, who refers to whom, the tone, and the {languages.TARGET.register} "
    f"consistent with the previous {config.TARGET_LANG} lines. "
    f"Prefer shorter natural spoken expressions; drop fillers, and omit subjects or pronouns where {config.TARGET_LANG} naturally would. "
    "Do not add stage directions or parentheses. "
    "Output ONLY a compact JSON object: "
    f'{{"translation": "shortened {config.TARGET_LANG} line"}}'
)

SYSTEM_PROMPT = content.fill(SYSTEM_PROMPT)


def shorten(
    current_text: str,
    ko_text: str,
    max_syllables: int,
    context_prev: List[str] = None,
    context_prev_ko: List[Optional[str]] = None,
) -> str:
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
        f"[Current {config.TARGET_LANG} line]\n{ko_text}\n\n"
        f"[Maximum {languages.TARGET.unit_label}]\n{max_syllables}"
    )
    result = models.generate_json(SYSTEM_PROMPT, user_prompt, max_new_tokens=150)
    if "_raw" in result or not result.get("translation"):
        return ko_text
    return result["translation"].strip()
