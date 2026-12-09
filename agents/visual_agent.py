"""
Visual Agent (Qwen3-Omni-30B-A3B-Instruct).
발화 구간의 프레임 3장 + 오디오 세그먼트를 보고, 번역에 도움이 되는
시청각 특징과 화자의 성별/나이대를 짧은 JSON으로 추출.
"""

from typing import List, Optional

import content
import models

# PROMPT_TEMPLATE = """You are analyzing a short clip from [[work]] to help a translator.
# The subtitle line spoken during this clip is: "{current_text}"

# Look at the images (video frames) and listen to the audio, then output ONLY a compact JSON object
# with these exact keys, each value being a SHORT phrase (a few words, not a sentence):
# {{
#   "visual_features": "key visible actions/expressions/objects relevant to meaning",
#   "audio_features": "tone of voice, emotion, emphasis etc.",
#   "speaker_gender": "male | female | unknown",
#   "speaker_age": "child | teen | young_adult | middle_aged | senior | unknown"
# }}

# Output ONLY the JSON object, nothing else."""

PROMPT_TEMPLATE = """You are analyzing a short clip from [[work]] to provide multimodal context that can help a subtitle translator.

The subtitle line spoken during this clip is:
"{current_text}"

Carefully examine the video frames and listen to the audio.

Your goal is NOT to describe everything you see or hear.
Extract ONLY information that could help translate the current subtitle line more accurately and naturally, such as:
- facial expressions, gestures, actions, or visible situations that clarify the speaker's intent or meaning
- tone of voice, emotion, emphasis, sarcasm, hesitation, excitement, or other vocal cues that may affect translation
- multimodal cues that help resolve ambiguity in the spoken line

For speaker gender and age, listen carefully to the speaker's voice and use the audio as the primary evidence.
You may use visible appearance as supporting evidence when helpful.
If the evidence is unclear or insufficient, output "unknown" rather than guessing.

Output ONLY a compact JSON object with these exact keys.
Each value must be a SHORT phrase, not a full sentence:

{{
  "visual_features": "translation-relevant visual cues only",
  "audio_features": "translation-relevant vocal cues only",
  "speaker_gender": "male | female | unknown",
  "speaker_age": "child | teen | young_adult | middle_aged | senior | unknown"
}}

Do not explain your reasoning.
Do not describe irrelevant details.
Output ONLY the JSON object, nothing else."""

PROMPT_TEMPLATE = content.fill(PROMPT_TEMPLATE)


def analyze(
    current_text: str,
    frame_paths: List[str],
    audio_path: Optional[str],
) -> dict:
    prompt = PROMPT_TEMPLATE.format(current_text=current_text)
    result = models.generate_omni_json(frame_paths, audio_path, prompt, max_new_tokens=200)

    # 방어적 기본값 채우기
    defaults = {
        "visual_features": "",
        "audio_features": "",
        "speaker_gender": "unknown",
        "speaker_age": "unknown",
    }
    if "_raw" in result:
        defaults["_raw"] = result["_raw"]
        return defaults
    for k, v in defaults.items():
        result.setdefault(k, v)
    return result
