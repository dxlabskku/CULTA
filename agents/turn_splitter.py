"""
Turn Splitter (EXAONE4.5-33B).
한 자막 행에 여러 화자의 턴이 섞여 있을 때 ("-Let me get you some coffee. -Thanks."),
행 단위로 만든 최종 한국어 번역을 턴별 한국어로 나눈다. 더빙은 턴마다 다른 화자 목소리로 생성된다.

순서
  1) 번역문에 "-" 턴 표기가 그대로 남아 있고 개수가 맞으면 그대로 분할 (LLM 호출 없음)
  2) EXAONE에게 영어 턴 목록에 맞춰 번역문을 나누게 함 (개수 검증, 최대 2회)
  3) 그래도 실패하면 턴마다 따로 번역 (translator_agent)
"""

from typing import List, Optional

import config
import content
import models
from data_loader import split_turns

SYSTEM_PROMPT = (
    f"You are a dubbing script editor for [[work]] ({config.SOURCE_LANG}->{config.TARGET_LANG}). "
    f"One subtitle line contains several speakers' turns. You are given the {config.SOURCE_LANG} turns in order and the {config.TARGET_LANG} "
    f"translation of the whole line. Split the {config.TARGET_LANG} translation into exactly the same number of turns, so that "
    f"each {config.TARGET_LANG} turn is what that {config.SOURCE_LANG} turn's speaker says. Reuse the given {config.TARGET_LANG} wording; only move "
    "text between turns or make the minimum edit needed so each turn reads naturally on its own. "
    "Do not add stage directions, speaker names, or leading dashes. "
    f'Output ONLY a compact JSON object: {{"turns": ["{config.TARGET_LANG} turn 1", "{config.TARGET_LANG} turn 2", ...]}}'
)

SYSTEM_PROMPT = content.fill(SYSTEM_PROMPT)


def _clean(s: str) -> str:
    return s.strip().lstrip("-").strip()


def split(
    source_text: str,
    turns_en: List[str],
    ko_text: str,
    context_prev: Optional[List[str]] = None,
) -> dict:
    n = len(turns_en)
    if n <= 1:
        return {"turns": [_clean(ko_text)], "method": "single"}

    # 1) 번역문에 "-" 표기가 남아 있는 경우
    parts = split_turns(ko_text)
    if len(parts) == n and all(p.strip() for p in parts):
        return {"turns": [_clean(p) for p in parts], "method": "dash"}

    # 2) LLM 분할
    en_block = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(turns_en))
    user_prompt = (
        f"[{config.SOURCE_LANG} turns ({n})]\n{en_block}\n\n"
        f"[{config.TARGET_LANG} translation of the whole line]\n{ko_text}\n\n"
        f"[Number of {config.TARGET_LANG} turns to output]\n{n}"
    )
    raws = []
    for _ in range(2):
        result = models.generate_json(SYSTEM_PROMPT, user_prompt, max_new_tokens=250)
        turns = result.get("turns") if isinstance(result, dict) else None
        if isinstance(turns, list) and len(turns) == n and all(isinstance(t, str) and _clean(t) for t in turns):
            return {"turns": [_clean(t) for t in turns], "method": "llm"}
        raws.append(result)

    # 3) 턴별 개별 번역
    from agents import translator_agent

    ctx = list(context_prev or [])
    out = []
    for t in turns_en:
        tr = translator_agent.translate(t, ctx)
        out.append(_clean(tr.get("translation") or t))
        ctx = (ctx + [t])[-config.NUM_CONTEXT_UTTERANCES:]
    return {"turns": out, "method": "per_turn_translate", "_llm_raw": raws}
