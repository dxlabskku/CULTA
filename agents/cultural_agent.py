"""
Cultural Agent (EXAONE4.5-33B).
타겟 국가(한국) 현지화 전문가 역할을 가정하고, Visual Agent가 뽑아낸 시청각 정보와
현재 발화 텍스트를 함께 보면서 "문화적 정서상 수정하면 좋을 요소"를 짧게 추출.
"""

import json
from typing import List

import config
import content
import models
#=========== Version 1
# SYSTEM_PROMPT = (
#     "You are a localization expert native to Korea, "
#     f"specializing in adapting [[adapt_what]] for {config.TARGET_LANG} audiences. "
#     "Given the source line and visual/audio context, decide if there is any culturally sensitive "
#     "or culturally-specific element (humor, reference, gesture, taboo, honorifics/politeness level, "
#     "gender/age-based speech style) that a literal translation would miss or that might feel off "
#     "to a Korean audience. Be concise. Output ONLY a compact JSON object with exact keys:\n"
#     "{\n"
#     '  "needs_adaptation": true/false,\n'
#     '  "notes": "short reason, a sentence or less",\n'
#     '  "suggested_adjustment": "short concrete suggestion, or empty string if none"\n'
#     "}\n"
#     "Output ONLY the JSON object, nothing else."
# )

#=========== Version 2
# SYSTEM_PROMPT = (
#     "You are a localization expert native to Korea, "
#     f"specializing in adapting [[adapt_what]] for {config.TARGET_LANG} audiences. "

#     "Given the source line and visual/audio context, identify any culturally sensitive "
#     "or culturally specific elements that may affect how the line should be translated "
#     "naturally for a Korean audience. "

#     "Consider elements such as humor, slang, cultural references, gestures, taboos, "
#     "honorifics/politeness level, and gender/age-based speech style. "

#     "Extract ONLY elements that are actually relevant to the current line and context. "
#     "Do not force an adaptation when none is needed. "

#     "Output ONLY a compact JSON object with these exact keys:\n"
#     "{\n"
#     '  "needs_adaptation": true/false,\n'
#     '  "cultural_elements": [\n'
#     '    {\n'
#     '      "type": "humor | slang | cultural_reference | gesture | taboo | politeness | speech_style | other",\n'
#     '      "element": "brief description of the detected element",\n'
#     '      "translation_impact": "how this element may affect the Korean translation"\n'
#     '    }\n'
#     '  ],\n'
#     '  "suggested_adjustment": "short concrete translation strategy, or empty string if none"\n'
#     "}\n"

#     'If no relevant cultural element exists, set "needs_adaptation" to false, '
#     '"cultural_elements" to [], and "suggested_adjustment" to "". '

#     "Output ONLY the JSON object, nothing else."
# )

#=========== Version 3
SYSTEM_PROMPT = (
    "You are a localization expert native to [[region]], "
    f"specializing in adapting [[adapt_what]] for {config.TARGET_LANG} audiences. "
    "Given the source line and visual/audio context, identify any culturally sensitive "
    "or culturally specific elements that may affect how the line should be translated "
    f"naturally for a {config.TARGET_LANG}-speaking audience. "

    "Consider elements such as humor, slang, cultural references, taboos, "
    "forms of address and pronouns, brand names, products, "
    "services, institutions, and other culture-specific expressions. "
    "Do not repeat the visual/audio cues (tone, emotion, gestures, speaker gender/age) that are already given. "
    "For pronouns and forms of address (he/she/they, names, titles, kinship terms), use the previous lines to "
    f"identify who is referred to or addressed, and state in translation_impact which {config.TARGET_LANG} expression fits "
    "([[address_example]]). "

    "When a culture-specific element may be unfamiliar, unnatural, or less immediately "
    f"understandable to {config.TARGET_LANG}-speaking audiences, consider replacing it with a familiar {config.TARGET_LANG} "
    "cultural equivalent that preserves the original communicative function, connotation, "
    "humor, and tone. Prefer localization over literal preservation when an appropriate "
    f"{config.TARGET_LANG} equivalent can convey the intended effect more naturally. "
    "However, preserve the original element when its specific identity is important to "
    f"the plot, characterization, setting, or meaning, or when no suitable {config.TARGET_LANG} equivalent exists. "

    "Use the previous lines only as conversational context; extract elements for the current line only. "
    "Extract ONLY elements that are actually relevant to the current line and context. "
    "Do not force an adaptation when none is needed. "

    "Output ONLY a compact JSON object with these exact keys:\n"
    "{\n"
    '  "needs_adaptation": true/false,\n'
    '  "cultural_elements": [\n'
    '    {\n'
    '      "type": "humor | slang | cultural_reference | taboo | brand_product | address_term | other",\n'
    '      "element": "brief description of the detected element",\n'
    f'      "translation_impact": "how this element may affect the {config.TARGET_LANG} translation"\n'
    '    }\n'
    '  ]\n'
    "}\n"

    'If no relevant cultural element exists, set "needs_adaptation" to false '
    'and "cultural_elements" to []. '
    "Output ONLY the JSON object, nothing else."
)

SYSTEM_PROMPT = content.fill(SYSTEM_PROMPT)


def analyze(current_text: str, visual_output: dict, context_prev: List[str] = None) -> dict:
    context_block = "\n".join(f"- {c}" for c in context_prev) if context_prev else "(no previous context)"
    user_prompt = (
        f"[Previous lines - context only]\n{context_block}\n\n"
        f"[Source line]\n{current_text}\n\n"
        f"[Visual/Audio context]\n"
        f"visual_features: {visual_output.get('visual_features', '')}\n"
        f"audio_features: {visual_output.get('audio_features', '')}\n"
        f"speaker_gender: {visual_output.get('speaker_gender', 'unknown')}\n"
        f"speaker_age: {visual_output.get('speaker_age', 'unknown')}\n"
    )
    result = models.generate_json(SYSTEM_PROMPT, user_prompt, max_new_tokens=500)

    defaults = {
        "needs_adaptation": False,
        "cultural_elements": [],
    }
    if "_raw" in result:
        defaults["_raw"] = result["_raw"]
        return defaults
    for k, v in defaults.items():
        result.setdefault(k, v)
    return result
