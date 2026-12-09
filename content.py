"""
작품(컨텐츠) 설정 (원문/번역 언어는 languages.py, --source-lang / --target-lang).

넣는 작품에 따라 에이전트 프롬프트의 [[키]] 자리가 자동으로 채워진다.
  - 작품 정보: --content contents/<작품>.json  또는  --title "Friends" --genre sitcom [--year 1994]
  - 장르(genre)별 문구 세트(GENRE_PRESETS)에서 기본 문구를 만들고, json의 overrides로 개별 문구를 덮어쓸 수 있다.
  - 데이터 경로(영상/자막)는 여기 넣지 않는다 -> 실행 스크립트의 옵션(--video, --subtitle ...)으로 받는다.

json 형식 (경로 없음):
  {
    "title": "Friends", "genre": "sitcom", "year": 1994,          # title/year 생략 가능
    "voice_mode": "preset" | "clone",                              # 생략 시 preset
    "character_voices": {"monica": "sohee", ...},                  # preset 모드: 자막 화자 라벨 -> 프리셋 목소리
    "overrides": {"work_line": "a 'Friends' line"}                 # 자동 문구 대신 쓸 문구 (키는 SLOTS 중 하나)
  }
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Optional

import languages

# 프롬프트에 들어가는 자리(키) 목록. 에이전트 프롬프트의 [[키]]와 같다.
SLOTS = ["work", "work_line", "genre", "adapt_what", "performance_rule", "delivery_examples", "multi_turn_example"]

# 장르별 문구 세트. {title_q} = " 'Friends'" (제목 없으면 빈칸), {genre}, {work} 를 쓸 수 있다.
GENRE_PRESETS = {
    "_default": {
        "work": "the {genre}{title_q}",
        "work_line": "a line from {work}",
        "genre": "{genre}",
        "adapt_what": "{src} {genre} dialogue",
        "performance_rule": "This is a {genre}: do not assume sadness or seriousness unless the voice clearly shows it.",
        "delivery_examples": "casual storytelling, sarcastic remark, restrained anger",
        "multi_turn_example": "'{sample_turns}' -> {tgt_turns}",
    },
    "sitcom": {"adapt_what": "{src} sitcom dialogue"},
    "film": {"adapt_what": "{src} film subtitles"},
    "news": {
        "adapt_what": "{src} TV news",
        "performance_rule": "This is TV news (narration, interviews): the usual delivery is a measured broadcast or "
                            "conversational tone; do not assume strong emotion unless the voice clearly shows it.",
        "delivery_examples": "calm news narration, warm interview answer, enthusiastic report",
    },
}


def build(info: dict) -> dict:
    """작품 정보(dict) -> 프롬프트 문구 + 목소리 설정."""
    genre = (info.get("genre") or "video").strip()
    title = (info.get("title") or "").strip()
    year = info.get("year")
    ctx = {"genre": genre, "title": title, "title_q": f" '{title}'" if title else "",
           "title_paren": f" ({title})" if title else "", "year_sfx": f" ({year})" if year else "",
           "src": languages.SOURCE.name, "tgt": languages.TARGET.name,
           "sample_turns": languages.SOURCE.sample_turns, "tgt_turns": languages.TARGET.multi_turn_example}
    preset = {**GENRE_PRESETS["_default"], **GENRE_PRESETS.get(genre, {})}
    overrides = info.get("overrides") or {}
    bad = set(overrides) - set(SLOTS)
    if bad:
        raise ValueError(f"overrides에 모르는 키 {sorted(bad)}. 가능한 키: {SLOTS}")
    p = {}
    for k in SLOTS:  # 순서대로 채운다 (work를 먼저 만들어야 work_line에서 쓸 수 있음)
        p[k] = overrides[k] if k in overrides else preset[k].format(**{**ctx, **p})
    p["title"], p["character_voices"] = title, dict(info.get("character_voices") or {})
    # 프롬프트의 [[src]] [[tgt]] 등 (언어 설정)
    p["src"], p["tgt"] = languages.SOURCE.name, languages.TARGET.name
    p["region"] = languages.TARGET.region
    p["address_example"] = languages.TARGET.address_example or ("e.g. 'she' = the speaker's mother -> use the kinship term rather than a bare pronoun")
    p.setdefault("genre", genre)
    p["voice_mode"] = info.get("voice_mode") or "preset"  # 기본 preset (dub_v2)
    return p


def load(path: Optional[str] = None, title: Optional[str] = None, genre: Optional[str] = None,
         year: Optional[str] = None) -> dict:
    info = json.load(open(path, encoding="utf-8")) if path else {}
    for k, v in (("title", title), ("genre", genre), ("year", year)):
        if v:
            info[k] = v
    return build(info)


def add_args(p: argparse.ArgumentParser):
    languages.add_args(p)
    g = p.add_argument_group("작품(컨텐츠)")
    g.add_argument("--content", default=None, help="작품 설정 json (contents/*.json)")
    g.add_argument("--title", default=None, help="작품 제목 (json 값을 덮어씀)")
    g.add_argument("--genre", default=None, help="장르: " + ", ".join(k for k in GENRE_PRESETS if k != "_default") + " 또는 아무 단어")
    g.add_argument("--year", default=None, help="제작 연도 (선택)")
    g.add_argument("--voice-mode", choices=["clone", "preset"], default=None,
                   help="더빙 방식 (기본: 작품 json의 voice_mode, 없으면 preset)")


def setup_from_argv(argv=None) -> dict:
    """실행 스크립트 맨 위에서 호출: 작품 옵션만 먼저 읽어 P를 정한다 (에이전트 import 전에)."""
    global P, NAME
    p = argparse.ArgumentParser(add_help=False)
    add_args(p)
    a, _ = p.parse_known_args(argv)
    languages.set_pair(a.source_lang, a.target_lang)  # config/에이전트 import 전에 언어 확정
    P = load(a.content, a.title, a.genre, a.year)
    if a.voice_mode:
        P["voice_mode"] = a.voice_mode
    os.environ.setdefault("DUB_VOICE_MODE", P["voice_mode"])  # config.VOICE_MODE
    NAME = (os.path.splitext(os.path.basename(a.content))[0] if a.content else
            re.sub(r"\W+", "_", P["title"] or P["genre"]).strip("_").lower() or "content")
    return P


# 기본값 (작품 옵션 없이 import 된 경우): 일반 영상
P = build({})
NAME = "content"

_KEY = re.compile(r"\[\[(\w+)\]\]")


def fill(s: str) -> str:
    """프롬프트 안의 [[키]]를 현재 작품 값으로 바꾼다."""
    return _KEY.sub(lambda m: P[m.group(1)], s)
