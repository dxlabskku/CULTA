"""
자막 타이밍 재정렬.

CSV 자막(friends_eng_all.csv)은 영어 텍스트는 맞지만 영상(BluRay)과 판본이 달라서
- 시간이 계단식으로 밀리고 (S01E01 기준 끝부분에서 +380초),
- 영상에 아예 없는 대사가 섞여 있다 (예: s01e01_u0019~u0021).
그래서 CSV 시간은 쓰지 않고, CSV 텍스트를 다음 두 기준에 단어 단위로 정렬해서 시간을 다시 구한다.

  1) mkv 내장 자막(SDH): 영상 기준 시간. 대사 표시 구간이라 실제 발화보다 약간 넓다.
  2) Whisper 단어 타임스탬프(분리된 보컬 트랙): 실제 발화 시작/끝.

둘 다 맞으면 ASR 구간을 내장 자막 구간 안으로 제한해서 쓰고, 하나만 맞으면 그것을 쓴다.
어디에도 매칭되지 않으면 status="absent" -> 번역(문맥용)은 하되 더빙하지 않는다.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

import audio_utils
import config
import languages
import models


# ---------------------------------------------------------------------------
# 텍스트 정규화
# ---------------------------------------------------------------------------
_SPEAKER_LABEL = re.compile(r"\b([A-Z][A-Z.'\- ]*[A-Z])\s*:")


def norm_tokens(text: str) -> List[str]:
    t = text.replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", t)  # SDH 효과음, (Pilot) 같은 괄호
    t = _SPEAKER_LABEL.sub(" ", t)
    t = t.lower()
    t = re.sub(r"\s*'\s*", "'", t)  # CSV의 "I' m", "you' re" 표기
    t = t.replace("'", "")
    return languages.tokenize(t, languages.SOURCE)  # 원문 언어별 (띄어쓰기 없는 언어는 글자 단위)


# ---------------------------------------------------------------------------
# 1) mkv 내장 자막
# ---------------------------------------------------------------------------
def _srt_ts(s: str) -> int:
    h, m, rest = s.strip().split(":")
    sec, ms = rest.replace(".", ",").split(",")
    return int(h) * 3600000 + int(m) * 60000 + int(sec) * 1000 + int(ms)


def embedded_srt_path(video_path: str, season: int, episode: int) -> Optional[str]:
    """mkv 내장 자막(첫 자막 트랙)을 에피소드 캐시에 추출한 경로. 자막 트랙이 없으면 None."""
    srt_path = os.path.join(audio_utils.episode_cache_dir(season, episode), "embedded.srt")
    if not os.path.exists(srt_path):
        try:
            audio_utils._run([config.FFMPEG_BIN, "-y", "-v", "error", "-i", video_path, "-map", "0:s:0", srt_path])
        except RuntimeError:
            return None
    return srt_path


def load_embedded_srt(video_path: str, season: int, episode: int) -> List[dict]:
    """내장 자막 cue 목록. 각 cue: {start_ms, end_ms, text, tokens:[(token, speaker)]}. 없으면 []."""
    srt_path = embedded_srt_path(video_path, season, episode)
    if srt_path is None:
        return []

    cues = []
    for block in open(srt_path, encoding="utf-8-sig").read().strip().split("\n\n"):
        lines = block.strip().split("\n")
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        a, b = lines[idx].split("-->")
        text = " ".join(lines[idx + 1:])
        text = re.sub(r"<[^>]+>", "", text)  # <i> 태그

        # 화자 라벨(SDH "MONICA:")을 토큰 단위로 기록
        tokens = []
        speaker = None
        pos = 0
        for m in _SPEAKER_LABEL.finditer(text):
            tokens += [(w, speaker) for w in norm_tokens(text[pos:m.start()])]
            speaker = m.group(1).strip().lower()
            pos = m.end()
        tokens += [(w, speaker) for w in norm_tokens(text[pos:])]
        if tokens:
            cues.append({"start_ms": _srt_ts(a), "end_ms": _srt_ts(b), "text": text, "tokens": tokens})
    return cues


# ---------------------------------------------------------------------------
# 2) Whisper 단어 타임스탬프
# ---------------------------------------------------------------------------
def _window_bounds(y: np.ndarray, sr: int) -> List[tuple]:
    """보컬이 조용한 지점을 경계로 하는 ASR_WINDOW_SEC 이하의 창들."""
    hop = sr // 100
    frame_rms = np.sqrt(np.convolve(np.square(y), np.ones(hop) / hop, mode="same"))[::hop]
    win, search = int(config.ASR_WINDOW_SEC * 100), int(config.ASR_WINDOW_SEARCH_SEC * 100)
    n = len(frame_rms)
    bounds, pos = [], 0
    while pos < n:
        end = pos + win
        if end >= n:
            bounds.append((pos * hop, len(y)))
            break
        lo = end - search
        cut = lo + int(np.argmin(frame_rms[lo:end]))
        bounds.append((pos * hop, cut * hop))
        pos = cut
    return bounds


def run_asr_words(vocals_path: str, season: int, episode: int) -> List[dict]:
    """보컬 트랙 전체를 Whisper로 받아쓰고 단어별 [start_ms, end_ms]를 반환 (캐시)."""
    cdir = audio_utils.episode_cache_dir(season, episode)
    cache = os.path.join(cdir, f"asr_words_{languages.SOURCE.code}.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))

    import torch

    model, processor = models.get_asr_model()
    tok = processor.tokenizer
    special = set(tok.all_special_ids)
    sr = 16000
    y = audio_utils.load_mono(vocals_path, sr)

    words = []
    for a, b in _window_bounds(y, sr):
        chunk = y[a:b]
        if len(chunk) < sr // 2 or audio_utils.rms(chunk) < 1e-3:
            continue
        feats = processor(chunk, sampling_rate=sr, return_tensors="pt").input_features
        feats = feats.to(model.device, model.dtype)
        with torch.no_grad():
            out = model.generate(feats, language=languages.SOURCE.whisper, task="transcribe", return_token_timestamps=True)
        seq = out["sequences"][0].tolist()
        ts = out["token_timestamps"][0].tolist()
        n = min(len(seq), len(ts))
        offset_ms = a / sr * 1000

        cur = None
        for i in range(n):
            tid = seq[i]
            if tid in special or tid >= tok.eos_token_id:
                continue
            piece = tok.decode([tid])
            t0 = offset_ms + ts[i] * 1000
            t1 = offset_ms + (ts[i + 1] if i + 1 < len(ts) else ts[i]) * 1000
            if cur is None or piece.startswith(" ") or languages.SOURCE.spaceless:
                if cur:
                    words.append(cur)
                cur = {"w": piece.strip(), "start_ms": int(t0), "end_ms": int(t1)}
            else:
                cur["w"] += piece
                cur["end_ms"] = int(t1)
        if cur:
            words.append(cur)

    json.dump(words, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return words


# ---------------------------------------------------------------------------
# CSV 텍스트 <-> 기준 토큰열 정렬
# ---------------------------------------------------------------------------
def _match(csv_tokens: List[str], ref_tokens: List[str]) -> Dict[int, int]:
    """CSV 토큰 위치 -> 기준 토큰 위치 (단조 증가하는 매칭만)."""
    sm = difflib.SequenceMatcher(None, csv_tokens, ref_tokens, autojunk=False)
    m = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            m[a + k] = b + k
    return m


def align_episode(episode_utts, video_path: str, vocals_path: str) -> Dict[str, dict]:
    """
    episode_utts: 한 에피소드의 전체 Utterance (순서대로). 부분 실행이어도 정렬은 에피소드 전체로 해야 안정적.
    반환: uid -> {status, start_ms, end_ms, source, coverage_srt, coverage_asr, speaker_label, csv_start_ms}
    """
    s, e = episode_utts[0].season, episode_utts[0].episode
    cues = load_embedded_srt(video_path, s, e)
    asr_words = run_asr_words(vocals_path, s, e)

    # CSV 토큰열 (토큰 -> 대사 번호, 대사 내 위치)
    csv_tokens, csv_owner = [], []
    line_tokens = []
    for li, u in enumerate(episode_utts):
        toks = norm_tokens(u.text)
        line_tokens.append(toks)
        for k, w in enumerate(toks):
            csv_tokens.append(w)
            csv_owner.append((li, k))

    # 내장 자막 토큰열: cue 안에서 토큰 위치에 따라 시간을 선형 배분
    srt_tokens, srt_time, srt_speaker, srt_cue_first = [], [], [], []
    for c in cues:
        n = len(c["tokens"])
        dur = c["end_ms"] - c["start_ms"]
        for k, (w, spk) in enumerate(c["tokens"]):
            srt_tokens.append(w)
            srt_time.append((c["start_ms"] + dur * k / n, c["start_ms"] + dur * (k + 1) / n))
            srt_speaker.append(spk)
            srt_cue_first.append(k == 0)

    # ASR 토큰열 (한 단어가 여러 토큰이 될 수 있음: "twenty-five")
    # Whisper(DTW) 단어 끝은 다음 단어 시작까지 늘어나므로 글자 수 기반 상한을 둔다
    asr_tokens, asr_time = [], []
    for wd in asr_words:
        cap = wd["start_ms"] + config.ALIGN_WORD_MS_PER_CHAR * len(wd["w"]) + config.ALIGN_WORD_BASE_MS
        for t in norm_tokens(wd["w"]):
            asr_tokens.append(t)
            asr_time.append((wd["start_ms"], min(wd["end_ms"], cap)))

    srt_map = _match(csv_tokens, srt_tokens) if srt_tokens else {}
    asr_map = _match(csv_tokens, asr_tokens) if asr_tokens else {}

    # 대사별로 매칭 결과 모으기
    per_line = [{"srt": [], "asr": []} for _ in episode_utts]
    for gi, (li, k) in enumerate(csv_owner):
        if gi in srt_map:
            per_line[li]["srt"].append((k, srt_map[gi]))
        if gi in asr_map:
            per_line[li]["asr"].append((k, asr_map[gi]))

    tol = config.ALIGN_SRT_TOLERANCE_SEC * 1000
    miss = config.ALIGN_SEC_PER_MISSING_WORD * 1000
    result = {}
    for li, u in enumerate(episode_utts):
        n = len(line_tokens[li])
        rec = {
            "status": "absent", "start_ms": None, "end_ms": None, "source": None,
            "coverage_srt": 0.0, "coverage_asr": 0.0, "speaker_label": None,
            "csv_start_ms": u.eng_start_ms,
        }
        if n == 0:
            result[u.uid] = rec
            continue

        srt_hits, asr_hits = per_line[li]["srt"], per_line[li]["asr"]
        rec["coverage_srt"] = round(len(srt_hits) / n, 2)
        rec["coverage_asr"] = round(len(asr_hits) / n, 2)

        srt_win = None
        srt_start_exact = False  # 대사가 cue 첫 토큰에서 시작하면 cue 시작 시각이 곧 발화 시작
        if srt_hits and rec["coverage_srt"] >= config.ALIGN_MIN_COVERAGE:
            srt_win = (srt_time[srt_hits[0][1]][0], srt_time[srt_hits[-1][1]][1])
            srt_start_exact = srt_hits[0][0] == 0 and srt_cue_first[srt_hits[0][1]]
            spk = Counter(srt_speaker[j] for _, j in srt_hits if srt_speaker[j])
            rec["speaker_label"] = spk.most_common(1)[0][0] if spk else None

        asr_win = None
        if asr_hits and rec["coverage_asr"] >= config.ALIGN_MIN_COVERAGE:
            k0, j0 = asr_hits[0]
            k1, j1 = asr_hits[-1]
            # ASR이 놓친 앞/뒤 단어만큼 구간을 늘려준다
            asr_win = (asr_time[j0][0] - k0 * miss, asr_time[j1][1] + (n - 1 - k1) * miss)

        if srt_win and asr_win and asr_win[1] >= srt_win[0] - tol and asr_win[0] <= srt_win[1] + tol:
            # 시작: Whisper 단어 시작은 이전 단어 끝에 붙어 일찍 잡히므로 SDH cue 시작을 우선.
            # 끝: SDH cue 끝은 표시 시간이라 길게 잡히므로 (상한을 둔) ASR 단어 끝을 사용.
            start = srt_win[0] if srt_start_exact else max(asr_win[0], srt_win[0] - tol)
            end = min(asr_win[1], srt_win[1] + tol)
            if end - start < config.ALIGN_MIN_DUR_MS:
                end = max(srt_win[1], start + config.ALIGN_MIN_DUR_MS)
            rec.update(status="aligned", source="asr+srt", start_ms=int(start), end_ms=int(end))
        elif srt_win:
            rec.update(status="aligned", source="srt", start_ms=int(srt_win[0]), end_ms=int(srt_win[1]))
        elif asr_win and rec["coverage_asr"] >= config.ALIGN_MIN_COVERAGE_ASR_ONLY and (not cues or n >= 3):
            # 내장 자막이 있는데 거기엔 없고 ASR에만 있으면 짧은 대사는 오매칭 위험이 커서 3단어 이상만 인정
            rec.update(status="aligned", source="asr", start_ms=int(asr_win[0]), end_ms=int(asr_win[1]))
        rec["turns"] = _turn_windows(u, rec, n, asr_hits, srt_hits, asr_time, srt_time, srt_speaker, miss)
        result[u.uid] = rec

    _enforce_monotonic(episode_utts, result)
    return result


def _turn_windows(u, rec, n, asr_hits, srt_hits, asr_time, srt_time, srt_speaker, miss) -> List[dict]:
    """
    한 행 안의 화자 턴별 시간 구간. 행 구간 [start, end] 안에서
    턴 경계는 (1) 턴 토큰의 ASR 단어 시간 (2) 내장 자막 토큰 시간 (3) 토큰 수 비례 순으로 정한다.
    첫 턴 시작 = 행 시작, 마지막 턴 끝 = 행 끝. 인접 턴이 겹치면 가운데에서 자른다.
    """
    turn_texts = u.turns
    lens = [len(norm_tokens(t)) for t in turn_texts]
    # 대시 제거 전후로 토큰 수가 다르면(드묾) 비례로 맞춘다
    if sum(lens) != n and sum(lens) > 0:
        lens = [round(l * n / sum(lens)) for l in lens]
        lens[-1] = n - sum(lens[:-1])
    bounds, pos = [], 0
    for l in lens:
        bounds.append((pos, pos + max(l, 0)))
        pos += max(l, 0)

    turns = []
    for ti, (text, (a, b)) in enumerate(zip(turn_texts, bounds)):
        t = {"turn_idx": ti, "text": text, "n_tokens": b - a, "start_ms": None, "end_ms": None,
             "time_source": None, "coverage_asr": 0.0, "speaker_label": None}
        hits = [(k, j) for k, j in asr_hits if a <= k < b]
        shits = [(k, j) for k, j in srt_hits if a <= k < b]
        if b > a:
            t["coverage_asr"] = round(len(hits) / (b - a), 2)
        if shits:
            spk = Counter(srt_speaker[j] for _, j in shits if srt_speaker[j])
            t["speaker_label"] = spk.most_common(1)[0][0] if spk else None
        if rec["status"] == "aligned":
            if hits:
                (k0, j0), (k1, j1) = hits[0], hits[-1]
                t.update(start_ms=asr_time[j0][0] - (k0 - a) * miss,
                         end_ms=asr_time[j1][1] + (b - 1 - k1) * miss, time_source="asr")
            elif shits:
                (k0, j0), (k1, j1) = shits[0], shits[-1]
                t.update(start_ms=srt_time[j0][0], end_ms=srt_time[j1][1], time_source="srt")
        turns.append(t)

    if rec["status"] != "aligned":
        return turns

    S, E = rec["start_ms"], rec["end_ms"]
    dur = max(E - S, 1)
    for t, (a, b) in zip(turns, bounds):
        if t["start_ms"] is None:  # 단어 매칭이 없으면 토큰 수 비례로 배분
            t.update(start_ms=S + dur * a / max(n, 1), end_ms=S + dur * b / max(n, 1), time_source="proportional")
        t["start_ms"] = min(max(t["start_ms"], S), E)
        t["end_ms"] = min(max(t["end_ms"], S), E)
    turns[0]["start_ms"] = S
    turns[-1]["end_ms"] = E
    for prev, nxt in zip(turns, turns[1:]):
        if prev["end_ms"] > nxt["start_ms"]:
            mid = (prev["end_ms"] + nxt["start_ms"]) / 2
            prev["end_ms"], nxt["start_ms"] = mid, mid
    for t in turns:
        # 경계 보정으로 지나치게 짧아진 턴은 최소 길이를 보장 (다음 턴과 약간 겹칠 수 있음)
        t["start_ms"] = int(t["start_ms"])
        t["end_ms"] = int(max(t["end_ms"], t["start_ms"] + config.ALIGN_MIN_DUR_MS))
    return turns


def _enforce_monotonic(episode_utts, result: Dict[str, dict]):
    """정렬된 대사의 시작 시각이 역행하면 해당 대사는 신뢰할 수 없으므로 absent 처리."""
    last_start = -1
    for u in episode_utts:
        r = result[u.uid]
        if r["status"] != "aligned":
            continue
        if r["start_ms"] < last_start - 500:
            r.update(status="absent", source="non_monotonic", start_ms=None, end_ms=None)
            for t in r.get("turns", []):
                t.update(start_ms=None, end_ms=None, time_source=None)
            continue
        r["start_ms"] = max(r["start_ms"], 0)
        last_start = r["start_ms"]


def iter_aligned_turns(episode_utts, result: Dict[str, dict]):
    """정렬된 행의 턴을 시간 순서대로 (uid, turn_dict) 로 순회."""
    for u in episode_utts:
        r = result[u.uid]
        if r["status"] != "aligned":
            continue
        for t in r.get("turns", []):
            if t.get("start_ms") is not None:
                yield u.uid, t


def next_turn_starts(episode_utts, result: Dict[str, dict]) -> Dict[tuple, Optional[int]]:
    """(uid, turn_idx) -> 다음 턴(같은 행의 다음 턴 또는 다음 정렬된 행의 첫 턴)의 시작 시각."""
    seq = list(iter_aligned_turns(episode_utts, result))
    out = {}
    for i, (uid, t) in enumerate(seq):
        out[(uid, t["turn_idx"])] = seq[i + 1][1]["start_ms"] if i + 1 < len(seq) else None
    return out


def next_aligned_start(episode_utts, result: Dict[str, dict], uid: str) -> Optional[int]:
    """uid 다음에 오는 정렬된 대사의 시작 시각 (더빙 길이 상한 계산용)."""
    seen = False
    for u in episode_utts:
        if seen and result[u.uid]["status"] == "aligned":
            return result[u.uid]["start_ms"]
        if u.uid == uid:
            seen = True
    return None
