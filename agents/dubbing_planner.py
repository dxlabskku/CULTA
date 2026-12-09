"""
Dubbing Planner (Qwen3-Omni-30B-A3B-Instruct).
발화 구간의 프레임 + 원본 보컬(소스 분리된 대사 음성) + 원문 + 번역문 + 측정된 운율 수치를 보고,
TTS에 넘길 구조화된 연기 지시(JSON)를 만든다. to_instruct()가 이것을 TTS용 자연어 지시문으로 바꾼다.

원칙
- 감정(emotion)과 발화 방식(speaking_style)을 분리한다. (같은 분노라도 외침/속삭임)
- 음성과 표정이 충돌하면 음성을 우선한다. 표정은 보조 근거.
- 강조 단어는 번역문 안에 실제로 있는 단어만.
"""

import json
from typing import List, Optional

import config
import content
import models

PROMPT_TEMPLATE = """You are a voice director preparing a dub in [[tgt]] of a short clip from [[work]].

Original [[src]] line: "{source_text}"
[[tgt]] dubbing line: "{ko_text}"

Previous lines (context only):
{context_block}

Measured acoustics of the original speech (computed from the isolated vocal track):
{acoustics}

Watch the video frames and listen to the audio (isolated vocals of the original actor).
Describe HOW the line is performed so a [[tgt]] voice actor can reproduce the same performance.

Rules:
- Use the audio as the primary evidence for emotion and delivery. Use facial expressions only as supporting evidence.
  If the face and the voice disagree (e.g. smiling while speaking sarcastically), follow the voice and note the conflict.
- Keep emotion and speaking style separate: emotion is what the speaker feels; speaking style is how it is voiced.
- [[performance_rule]]
- "emphasis" must contain only words that appear exactly in the [[tgt]] dubbing line (0-2 words).
- If evidence is unclear, use "neutral"/"normal"/"unknown" rather than guessing.

Output ONLY a compact JSON object with these exact keys:
{{
  "emotion": {{"primary": "neutral | happy | amused | excited | surprised | confused | annoyed | angry | sad | worried | embarrassed | disgusted", "intensity": 0.0-1.0}},
  "speaking_style": {{"delivery": "short phrase, e.g. [[delivery_examples]]", "volume": "whisper | soft | normal | loud | shouting", "pace": "slow | normal | fast", "tension": "low | medium | high"}},
  "prosody": {{"pitch": "low | mid | high", "emphasis": ["..."], "pause_before_sec": 0.0}},
  "speaker": {{"gender": "male | female | unknown", "age": "child | teen | young_adult | middle_aged | senior | unknown"}},
  "visual_audio_conflict": "none, or a short note",
  "evidence": "short phrase",
  "confidence": 0.0-1.0
}}
Output ONLY the JSON object, nothing else."""

DEFAULT_PLAN = {
    "emotion": {"primary": "neutral", "intensity": 0.3},
    "speaking_style": {"delivery": "casual conversation", "volume": "normal", "pace": "normal", "tension": "low"},
    "prosody": {"pitch": "mid", "emphasis": [], "pause_before_sec": 0.0},
    "speaker": {"gender": "unknown", "age": "unknown"},
    "visual_audio_conflict": "none",
    "evidence": "",
    "confidence": 0.0,
}

PROMPT_TEMPLATE = content.fill(PROMPT_TEMPLATE)


def plan(
    source_text: str,
    ko_text: str,
    frame_paths: List[str],
    vocals_clip_path: Optional[str],
    acoustics: dict,
    context_prev: List[str] = None,
) -> dict:
    context_block = "\n".join(f"- {c}" for c in context_prev) if context_prev else "(no previous context)"
    prompt = PROMPT_TEMPLATE.format(
        source_text=source_text,
        ko_text=ko_text,
        context_block=context_block,
        acoustics=json.dumps(acoustics, ensure_ascii=False),
    )
    result = models.generate_omni_json(frame_paths, vocals_clip_path, prompt, max_new_tokens=400)

    out = json.loads(json.dumps(DEFAULT_PLAN))
    if "_raw" in result:
        out["_raw"] = result["_raw"]
        return out
    for k, v in result.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    # 한국어 문장에 없는 강조 단어는 버린다
    emphasis = out["prosody"].get("emphasis") or []
    out["prosody"]["emphasis"] = [w for w in emphasis if isinstance(w, str) and w and w in ko_text][:2]
    return out


_AGE_WORDS = {
    "child": "child", "teen": "teenage", "young_adult": "young adult",
    "middle_aged": "middle-aged", "senior": "elderly",
}


def to_instruct(p: dict, pace_override: Optional[str] = None) -> str:
    """Planner JSON -> Qwen3-TTS instruct 문장 (규칙 기반)."""
    emo = p.get("emotion", {})
    style = p.get("speaking_style", {})
    pros = p.get("prosody", {})
    spk = p.get("speaker", {})

    parts = []
    gender = {"male": "man", "female": "woman"}.get(spk.get("gender"), "person")
    age = _AGE_WORDS.get(spk.get("age"), "")
    # 어린이/청소년은 boy/girl 로 ("A child man" 방지)
    if spk.get("age") == "child":
        age, gender = "young", {"male": "boy", "female": "girl"}.get(spk.get("gender"), "child")
        if gender == "child":
            age = ""
    elif spk.get("age") == "teen":
        gender = {"male": "boy", "female": "girl"}.get(spk.get("gender"), "teenager")
        if gender == "teenager":
            age = ""
    parts.append(f"A {age + ' ' if age else ''}{gender} speaking natural, casual {config.TARGET_LANG} in a {content.P['genre']}.")

    primary = emo.get("primary", "neutral")
    try:
        intensity = float(emo.get("intensity", 0.3))
    except (TypeError, ValueError):
        intensity = 0.3
    if primary and primary != "neutral":
        level = "slightly " if intensity < 0.4 else ("very " if intensity > 0.75 else "")
        parts.append(f"Sound {level}{primary}.")
    if style.get("delivery"):
        parts.append(f"Delivery: {style['delivery']}.")

    pace = pace_override or style.get("pace", "normal")
    descr = []
    if style.get("volume") and style["volume"] != "normal":
        descr.append(f"{style['volume']} voice")
    if pace != "normal":
        descr.append(f"{pace} pace")
    if pros.get("pitch") and pros["pitch"] != "mid":
        descr.append(f"{pros['pitch']} pitch")
    if style.get("tension") == "high":
        descr.append("tense")
    if descr:
        parts.append("Use a " + ", ".join(descr) + ".")
    if pros.get("emphasis"):
        parts.append("Emphasize " + ", ".join(f"'{w}'" for w in pros["emphasis"]) + ".")
    return " ".join(parts)
