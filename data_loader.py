"""
Friends 자막 CSV 로더.

- season/episode 단위로 발화를 그룹핑
- 각 발화에 대해 (같은 에피소드 내) 과거 발화 최대 N개를 컨텍스트로 붙여줌
- eng_end 컬럼이 없는 CSV도 대응: 다음 줄의 eng_start를 end로 사용,
  에피소드의 마지막 줄은 DEFAULT_UTTERANCE_DURATION_MS만큼 더해서 사용
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from typing import List, Optional

import config
import languages


# 한 자막 행 안의 화자 전환 표기: "-Let me get you some coffee. -Thanks."
# 행이 "-"로 시작할 때만 턴으로 나눈다 ("I - I don't know" 같은 말더듬, "twenty-five", 말끊김 "--"는 제외).
_TURN_MARK = re.compile(r"(?:^|\s)-\s*(?=[^\s-])")


def split_turns(text: str) -> List[str]:
    """화자 턴 단위로 분할. 대시 표기가 없으면 [text] 그대로."""
    t = (text or "").strip()
    if not t.startswith("-") or t.startswith("--"):
        return [t]
    parts = [p.strip() for p in _TURN_MARK.split(t)]
    parts = [p for p in parts if p]
    return parts or [t]


@dataclass
class Utterance:
    season: int
    episode: int
    index_in_episode: int   # 에피소드 내 0-base 순번 (컨텍스트/디버깅용)
    eng_start_ms: int
    eng_end_ms: int
    text: str
    context_prev: List[str] = field(default_factory=list)  # 과거 발화 텍스트 (오래된 -> 최신 순)

    @property
    def uid(self) -> str:
        return f"s{self.season:02d}e{self.episode:02d}_u{self.index_in_episode:04d}"

    @property
    def turns(self) -> List[str]:
        """화자 턴별 영어 텍스트 (대시 표기 제거). 단일 화자 행이면 길이 1."""
        return split_turns(self.text)


def turn_uid(uid: str, turn_idx: int) -> str:
    return f"{uid}_t{turn_idx}"


def _to_ms(value: int) -> int:
    if config.TIMESTAMP_UNIT == "cs":
        return value * 10
    return value


def _detect_columns(fieldnames: List[str]) -> dict:
    """CSV 헤더 표기가 조금 달라도(EngStart, eng_start 등) 유연하게 매칭."""
    norm = {f.strip().lower(): f for f in fieldnames}

    def find(*candidates):
        for c in candidates:
            if c in norm:
                return norm[c]
        return None

    cols = {
        "season": find("season"),
        "episode": find("episode", "ep"),
        "eng_start": find("eng_start", "start", "eng_start_ms"),
        "eng_end": find("eng_end", "end", "eng_end_ms"),
        "eng": find("eng", "text", "english", "line"),
    }
    missing = [k for k in ("season", "episode", "eng_start", "eng") if cols[k] is None]
    if missing:
        raise ValueError(
            f"CSV에서 필수 컬럼을 찾지 못했습니다: {missing}. "
            f"실제 헤더: {fieldnames}"
        )
    return cols


def load_utterances(
    csv_path: str = None,
    season: Optional[int] = None,
    episode: Optional[int] = None,
    limit: Optional[int] = None,
    from_idx: Optional[int] = None,
    to_idx: Optional[int] = None,
) -> List[Utterance]:
    """
    csv_path: 자막 csv 경로 (기본 config.SUBTITLE_CSV_PATH)
    season/episode: 지정하면 해당 시즌(및 에피소드)만 필터링
    limit: 반환할 발화 개수 상한 (빠른 테스트용, 예: 20)
    from_idx/to_idx: 에피소드 내 발화 순번(index_in_episode, 0-base) 기준 구간 필터.
        둘 다 포함(inclusive). season/episode 필터링 뒤, limit 적용 전에 먼저 적용된다.
    """
    csv_path = csv_path or config.SUBTITLE_CSV_PATH

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = _detect_columns(reader.fieldnames)
        raw_rows = list(reader)

    # season/episode 필터링 전, 정렬을 위해 전체를 season/episode/start 순으로 정렬
    def _row_key(r):
        return (
            int(r[cols["season"]]),
            int(r[cols["episode"]]),
            int(r[cols["eng_start"]]),
        )

    raw_rows.sort(key=_row_key)

    # 에피소드별로 묶어서 eng_end 보완 + context 생성
    utterances: List[Utterance] = []
    current_key = None
    episode_rows: List[dict] = []

    def _flush_episode(key, rows):
        if not rows:
            return
        s, e = key
        texts = [r[cols["eng"]] for r in rows]
        for i, r in enumerate(rows):
            start_ms = _to_ms(int(r[cols["eng_start"]]))
            if cols["eng_end"] and r.get(cols["eng_end"]):
                end_ms = _to_ms(int(r[cols["eng_end"]]))
            elif i + 1 < len(rows):
                end_ms = _to_ms(int(rows[i + 1][cols["eng_start"]]))
            else:
                end_ms = start_ms + config.DEFAULT_UTTERANCE_DURATION_MS

            ctx_start = max(0, i - config.NUM_CONTEXT_UTTERANCES)
            context_prev = texts[ctx_start:i]

            utterances.append(
                Utterance(
                    season=s,
                    episode=e,
                    index_in_episode=i,
                    eng_start_ms=start_ms,
                    eng_end_ms=end_ms,
                    text=r[cols["eng"]],
                    context_prev=context_prev,
                )
            )

    for r in raw_rows:
        s = int(r[cols["season"]])
        e = int(r[cols["episode"]])
        if season is not None and s != season:
            continue
        if episode is not None and e != episode:
            continue

        key = (s, e)
        if current_key is None:
            current_key = key
        if key != current_key:
            _flush_episode(current_key, episode_rows)
            episode_rows = []
            current_key = key
        episode_rows.append(r)

    _flush_episode(current_key, episode_rows)
    return _filter(utterances, limit, from_idx, to_idx)


def _filter(utterances: List[Utterance], limit, from_idx, to_idx) -> List[Utterance]:
    if from_idx is not None or to_idx is not None:
        lo = from_idx if from_idx is not None else 0
        hi = to_idx if to_idx is not None else float("inf")
        utterances = [u for u in utterances if lo <= u.index_in_episode <= hi]

    if limit is not None:
        utterances = utterances[:limit]

    return utterances


# ---------------------------------------------------------------------------
# mkv 내장 자막(SDH)을 대사 원본으로 사용
# ---------------------------------------------------------------------------
_SRT_TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
# 줄 앞 화자 라벨: "MONICA:", "PHOEBE & JOEY:", "ALL:"
_LINE_SPEAKER = re.compile(r"^[A-Z][A-Z0-9.'&\- ]*[A-Z]\s*:\s*")
# 효과음/연출 표기: "[CAR HORNS HONKING]", "(Pilot)"
_SDH_NOISE = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def _srt_ms(h, m, s, ms) -> int:
    return int(h) * 3600000 + int(m) * 60000 + int(s) * 1000 + int(ms)


def _cue_text(lines: List[str]) -> str:
    """
    SDH cue 줄들 -> 대사 텍스트. 효과음/화자 라벨을 지우고, 화자 전환은 split_turns가 읽는
    "-A -B" 형식으로 맞춘다. 줄이 "-" 또는 화자 라벨로 시작하면 새 턴.
    """
    # 효과음 표기가 두 줄에 걸칠 수 있어서 ("[SPEAKING IN SPANISH\nON TV]") 줄로 나누기 전에 지운다
    block = _SDH_NOISE.sub(" ", re.sub(r"<[^>]+>", "", "\n".join(lines)))
    turns: List[str] = []
    for raw in block.split("\n"):
        line = raw.strip()
        new_turn = line.startswith("-") or bool(_LINE_SPEAKER.match(line))
        line = _LINE_SPEAKER.sub("", line.lstrip("- ").strip())
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            if new_turn:  # "CHANDLER:" 처럼 라벨만 있는 줄 -> 다음 줄부터 새 턴
                turns.append("")
            continue
        if new_turn or not turns:
            turns.append(line)
        else:
            turns[-1] = f"{turns[-1]} {line}".strip()
    turns = [t for t in turns if languages.has_text(t)]
    if len(turns) <= 1:
        return turns[0] if turns else ""
    return " ".join(f"-{t}" for t in turns)


def load_utterances_from_srt(
    srt_path: str,
    season: int,
    episode: int,
    limit: Optional[int] = None,
    from_idx: Optional[int] = None,
    to_idx: Optional[int] = None,
) -> List[Utterance]:
    """
    mkv 내장 자막의 cue 하나 = 발화 하나. 시간은 cue 표시 구간(영상 기준)을 그대로 쓴다.
    효과음만 있는 cue("[SIGHS]")는 제외. from_idx/to_idx/limit은 load_utterances와 같은 의미.
    """
    rows = []
    for block in open(srt_path, encoding="utf-8-sig").read().strip().split("\n\n"):
        lines = block.strip().split("\n")
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        m = _SRT_TS.search(lines[idx])
        if not m:
            continue
        text = _cue_text(lines[idx + 1:])
        if text:
            g = m.groups()
            rows.append((_srt_ms(*g[:4]), _srt_ms(*g[4:]), text))

    texts = [t for _, _, t in rows]
    utterances = []
    for i, (start_ms, end_ms, text) in enumerate(rows):
        utterances.append(Utterance(
            season=season, episode=episode, index_in_episode=i,
            eng_start_ms=start_ms, eng_end_ms=end_ms, text=text,
            context_prev=texts[max(0, i - config.NUM_CONTEXT_UTTERANCES):i],
        ))
    return _filter(utterances, limit, from_idx, to_idx)
