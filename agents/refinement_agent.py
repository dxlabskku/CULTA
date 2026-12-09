"""
Refinement Agent (EXAONE4.5-33B).
1차 번역 + Visual Agent 출력 + Cultural Agent 출력 + 과거 발화(최대 5개)를 보고,
1차 번역을 수정할지 판단 -> 수정하면 2차 번역, 아니면 1차 번역 그대로.
"""

from typing import List, Optional

import config
import content
import models
from data_loader import split_turns

# SYSTEM_PROMPT = (
#     f"You are a senior subtitle editor reviewing a {config.SOURCE_LANG}->{config.TARGET_LANG} "
#     "translation of [[work_line]], together with visual/audio context and a localization note. "
#     "Use the previous lines only as conversational context; do not translate them. "
#     "Where available, each previous line is followed by its Korean subtitle in parentheses; "
#     "keep terminology, tone and speech level consistent with those. "
#     "Decide whether the first-pass translation should be revised based on that context "
#     "(e.g. wrong tone, wrong politeness/honorific level for the speaker's age or gender, "
#     "missed sarcasm/emotion visible on screen, or a culturally awkward phrase). "
#     "If it is already fine, do NOT change it. Output ONLY a compact JSON object:\n"
#     "{\n"
#     '  "apply_changes": true/false,\n'
#     '  "translation": "final Korean subtitle line (revised if apply_changes else same as input)"\n'
#     "}\n"
#     "Output ONLY the JSON object, nothing else."
# )

SYSTEM_PROMPT = (
    f"You are a senior subtitle editor reviewing a {config.SOURCE_LANG}->{config.TARGET_LANG} "
    "translation of [[work_line]], together with visual/audio context and a localization note. "
    "Use the previous lines only as conversational context; do not translate them. "
    f"Where available, each previous line is followed by its {config.TARGET_LANG} subtitle in parentheses; "
    "keep terminology, tone, speech level and forms of address consistent with those. "
    "Decide whether the first-pass translation should be revised based on that context "
    "(e.g. wrong tone, wrong honorific level for the speaker's age or gender, "
    "inconsistent forms of address, missed sarcasm/emotion, or a culturally awkward phrase). "
    "If a reviewer's feedback is given, the revised translation must resolve it. "
    "The translation must be spoken words only, with no parentheticals or stage directions. "
    "If it is already fine, do NOT change it. Output ONLY a compact JSON object:\n"
    "{\n"
    '  "apply_changes": true/false,\n'
    f'  "translation": "final {config.TARGET_LANG} subtitle line (revised if apply_changes else same as input)"\n'
    "}\n"
    "Output ONLY the JSON object, nothing else."
)

SYSTEM_PROMPT = content.fill(SYSTEM_PROMPT)


def refine(
    current_text: str,
    translation_v1: str,
    visual_output: dict,
    cultural_output: dict,
    context_prev: List[str] = None,
    context_prev_ko: List[Optional[str]] = None,
    reviewer_feedback: str = None,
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
        f"[First-pass translation]\n{translation_v1}\n\n"
        f"[Visual/Audio context]\n"
        f"visual_features: {visual_output.get('visual_features', '')}\n"
        f"audio_features: {visual_output.get('audio_features', '')}\n"
        f"speaker_gender: {visual_output.get('speaker_gender', 'unknown')}\n"
        f"speaker_age: {visual_output.get('speaker_age', 'unknown')}\n\n"
        f"[Cultural note]\n"
        f"needs_adaptation: {cultural_output.get('needs_adaptation', False)}\n"
        f"cultural_elements: {cultural_output.get('cultural_elements', [])}\n"
    )
    if len(split_turns(current_text)) > 1:
        user_prompt += (
            "\n[Note] The source line has several speakers' turns marked with a leading '-'. Keep exactly one '-' "
            "at the start of each turn in the translation, in the same order.\n"
        )
    else:
        user_prompt += "\n[Note] The source line is spoken by one speaker; do not add '-' turn markers.\n"
    if reviewer_feedback:
        user_prompt += f"\n[Reviewer feedback on the previous attempt]\n{reviewer_feedback}\n"
    result = models.generate_json(SYSTEM_PROMPT, user_prompt, max_new_tokens=250)

    if "_raw" in result:
        # 파싱 실패 시 안전하게 1차 번역 유지
        return {"apply_changes": False, "translation": translation_v1, "_raw": result["_raw"]}

    result.setdefault("apply_changes", False)
    result.setdefault("translation", translation_v1)
    if not result["translation"]:
        result["translation"] = translation_v1
    return result
