"""
SRT 자막 로더 (원문 언어 무관). 영상/자막 경로와 구간은 run_srt.py 옵션으로 받는다.
(예전 parasite_ko_srt_loader.py 와 같은 동작)

원본 chaewon 파이프라인의 srt 경로(data_loader.load_utterances_from_srt + _cue_text)와 같은 방식:
  - cue 하나 = 발화 하나, 시간은 cue 표시 구간을 그대로 사용
  - 효과음/지문 "[웃으며]"는 지우고, 화자 라벨 "(연교)"는 speaker_label 로 옮기고, 화자 전환은 "-A -B" 형식으로
화자 라벨은 줄 앞 "(이름)"(한국어 자막) 또는 "NAME:"(영어 SDH) 둘 다 읽는다. 효과음 "[...]"는 지운다.
"""
from __future__ import annotations

import os
import re
import zlib
from typing import Dict, List, Tuple

import config
import languages
from data_loader import Utterance

SEASON = 1


def episode_id(video_path: str, offset_s: float) -> int:
    """영상마다 다른 에피소드 번호 (소스 분리/화자 캐시가 영상끼리 섞이지 않도록)."""
    return 100000 + zlib.crc32(f"{os.path.abspath(video_path)}|{offset_s}".encode()) % 900000

_TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)")
_NOISE = re.compile(r"\[[^\]]*\]")                 # [웃으며] [무전기 작동음]
_LABEL = re.compile(r"^(?:\(([^)]{1,8})\)|([A-Z][A-Z0-9.'&\- ]*[A-Z])\s*:)\s*")  # (연교) / MONICA:


def _sec(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _cue_turns(lines: List[str]) -> List[Tuple[str, str]]:
    """cue 줄들 -> [(speaker_label or None, text)] 턴 목록."""
    block = _NOISE.sub(" ", re.sub(r"<[^>]+>", "", "\n".join(lines)))
    turns: List[List] = []
    for raw in block.split("\n"):
        line = raw.strip()
        new_turn = line.startswith("-") or bool(_LABEL.match(line.lstrip("- ").strip()))
        line = line.lstrip("- ").strip()
        m = _LABEL.match(line)
        label = ((m.group(1) or (m.group(2) or '').lower()) or None) if m else None
        line = re.sub(r"\s+", " ", _LABEL.sub("", line)).strip()
        if not line:
            if new_turn:
                turns.append([label, ""])
            continue
        if new_turn or not turns:
            turns.append([label, line])
        else:
            if label and not turns[-1][0]:
                turns[-1][0] = label
            turns[-1][1] = f"{turns[-1][1]} {line}".strip()
    return [(l, t) for l, t in turns if languages.has_text(t)]


def load_clip(video_path: str, srt_path: str, offset_s: float = 0.0, duration_s: float = None
              ) -> Tuple[List[Utterance], Dict[str, dict], dict]:
    """video_path: 영상 (자막 시간 offset_s 지점부터 시작하는 클립이면 offset_s 지정)
    srt_path: 원문 SRT. offset_s~offset_s+duration_s 구간의 cue만 쓰고, 시간은 영상 기준으로 옮긴다."""
    EPISODE = episode_id(video_path, offset_s)
    config.CLIP_VIDEO_OVERRIDE[EPISODE] = video_path
    CLIP_START_S, CLIP_LEN_S = float(offset_s), float(duration_s) if duration_s else 1e9
    raw = open(srt_path, encoding="utf-8-sig").read()
    cues = []
    for b in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = b.strip().replace("\r", "").split("\n")
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None or not _TS.search(lines[idx]):
            continue
        g = _TS.search(lines[idx]).groups()
        s, e = _sec(*g[:4]) - CLIP_START_S, _sec(*g[4:]) - CLIP_START_S
        if s < 0 or s >= CLIP_LEN_S:
            continue
        turns = _cue_turns(lines[idx + 1:])
        if turns:
            cues.append((s, min(e, CLIP_LEN_S - 0.05), turns))

    utts, align_res, texts = [], {}, []
    last_label = None
    for i, (s, e, turns) in enumerate(cues):
        text = turns[0][1] if len(turns) == 1 else " ".join(f"-{t}" for _, t in turns)
        start_ms, end_ms = int(s * 1000), int(e * 1000)
        u = Utterance(season=SEASON, episode=EPISODE, index_in_episode=i, eng_start_ms=start_ms, eng_end_ms=end_ms,
                      text=text, context_prev=texts[-config.NUM_CONTEXT_UTTERANCES:])
        utts.append(u)
        texts.append(text)
        # 화자 라벨: 자막에 적힌 것 우선, 첫 턴에 없으면 직전 화자를 이어받는다 (추정)
        labels = []
        for k, (lab, _) in enumerate(turns):
            if lab:
                labels.append(lab)
            elif k == 0:
                labels.append(last_label)   # 이름이 없는 첫 턴 = 직전 cue의 첫 턴 화자 (추정)
            else:
                labels.append(None)
        last_label = labels[0] or last_label
        lens = [max(len(t), 1) for _, t in turns]
        tot, pos, tw = sum(lens), start_ms, []
        for k, l in enumerate(lens):
            seg_end = end_ms if k == len(lens) - 1 else int(pos + (end_ms - start_ms) * l / tot)
            tw.append({"turn_idx": k, "text": turns[k][1], "start_ms": pos, "end_ms": max(seg_end, pos + config.ALIGN_MIN_DUR_MS),
                       "time_source": "srt", "speaker_label": labels[k]})
            pos = seg_end
        align_res[u.uid] = {"status": "aligned", "source": "srt", "start_ms": start_ms, "end_ms": end_ms,
                            "speaker_label": labels[0], "turns": tw}
    return utts, align_res, {}


def load_ref_cues(srt_path: str, offset_s: float = 0.0, duration_s: float = None) -> List[dict]:
    """비교용 자막(예: 원래 번역 자막) -> [{start, end, text}] (영상 기준 초)."""
    raw = open(srt_path, encoding="utf-8-sig").read()
    out = []
    for b in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = b.strip().replace("\r", "").split("\n")
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None or not _TS.search(lines[idx]):
            continue
        g = _TS.search(lines[idx]).groups()
        st, en = _sec(*g[:4]) - offset_s, _sec(*g[4:]) - offset_s
        if st < 0 or (duration_s and st >= duration_s):
            continue
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", " ".join(lines[idx + 1:]))).strip()
        if text:
            out.append({"start": round(st, 3), "end": round(en, 3), "text": text})
    return out
