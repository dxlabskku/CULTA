"""
culture_news 로더 (라벨 json: 대사/구간/화자).

label/KNE_xxxxx.json 의 video.term[] (speaker_id, transcription, start, end[초]) 를
기존 파이프라인이 쓰는 Utterance + align_res(정렬 결과) 형식으로 바꾼다.
라벨에 대사 구간과 화자가 이미 있으므로 Whisper 정렬과 화자 클러스터링은 건너뛴다.

- uid: s01e{KNE번호}_u{순번}  (season=1 고정, episode=KNE 번호)
- "@이름N": 비식별화된 인명 토큰 -> 원문에는 그대로 두고(번역 프롬프트가 처리), 참조 클립 후보에서는 제외
- "&외국어 발화&": 외국어 음성 구간 -> 태그만 있으면 absent(번역/더빙 생략), 섞여 있으면 태그만 제거
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Tuple

import config
import languages
from data_loader import Utterance

SEASON = 1
_FOREIGN = "&외국어 발화&"
_NAME_TOKEN = re.compile(r"@이름\d+")


def clip_number(clip_id: str) -> int:
    return int(re.search(r"(\d+)", clip_id).group(1))


def load_clip(clip_id: str) -> Tuple[List[Utterance], Dict[str, dict], dict]:
    """clip_id: 'KNE_09372'. 반환: (utterances, align_res, label_meta)"""
    ep = clip_number(clip_id)
    for ext in config.VIDEO_EXTENSIONS:  # 영상 = video-dir/<클립id>.<확장자>
        vp = os.path.join(config.CULTURE_VIDEO_DIR, clip_id + ext)
        if os.path.exists(vp):
            config.CLIP_VIDEO_OVERRIDE[ep] = vp
            break
    with open(os.path.join(config.CULTURE_LABEL_DIR, f"{clip_id}.json"), encoding="utf-8") as f:
        label = json.load(f)
    terms = sorted(label["video"]["term"], key=lambda t: t["start"])
    spk_info = {s["speaker_id"]: s for s in label["video"].get("speakers_info", [])}

    utts: List[Utterance] = []
    align_res: Dict[str, dict] = {}
    texts: List[str] = []
    for i, t in enumerate(terms):
        raw = t["transcription"].strip()
        foreign = _FOREIGN in raw
        text = re.sub(r"\s+", " ", raw.replace(_FOREIGN, " ")).strip()
        start_ms, end_ms = int(round(t["start"] * 1000)), int(round(t["end"] * 1000))
        absent = (foreign and len(re.sub(r"[\W_]", "", text)) < 2) or not text
        end_ms = max(end_ms, start_ms + config.ALIGN_MIN_DUR_MS)

        u = Utterance(
            season=SEASON, episode=ep, index_in_episode=i, eng_start_ms=start_ms, eng_end_ms=end_ms,
            text=text or raw, context_prev=texts[-config.NUM_CONTEXT_UTTERANCES:],
        )
        utts.append(u)
        texts.append(u.text)

        has_name = bool(_NAME_TOKEN.search(text))
        ref_text = re.sub(r"\s+", " ", _NAME_TOKEN.sub("", text)).strip()
        sid = f"{clip_id}_spk{t['speaker_id']}"
        turn = {
            "turn_idx": 0, "text": ref_text, "n_tokens": len(languages.tokenize(text)),
            "start_ms": None if absent else start_ms, "end_ms": None if absent else end_ms,
            "time_source": None if absent else "label",
            # 참조 클립(ICL)의 ref_text는 실제 발화와 일치해야 하므로 이름 토큰/외국어가 섞인 턴은 후보에서 제외
            "coverage_asr": 0.0 if (has_name or foreign) else 1.0,
            "speaker_label": None, "speaker_id": sid, "spk_sim": 1.0, "suspect_multi_speaker": False,
            "speaker_gender": (spk_info.get(t["speaker_id"]) or {}).get("gender"),
            "speaker_age": (spk_info.get(t["speaker_id"]) or {}).get("age"),
        }
        align_res[u.uid] = {
            "status": "absent" if absent else "aligned", "source": "label",
            "start_ms": None if absent else start_ms, "end_ms": None if absent else end_ms,
            "speaker_label": None, "csv_start_ms": start_ms, "turns": [turn],
        }
    return utts, align_res, label


def read_clip_list(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
