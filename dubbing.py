"""
턴(화자 단위) 더빙: 목소리/참조 클립 선택 -> 길이 추정/재작성 -> TTS -> 길이 맞추기.

길이 기준
  target  = 정렬된 원본 발화 길이 (end - start)
  max_dur = min(다음 대사 시작까지 남은 시간, target * DUR_TOLERANCE + DUR_EXTRA_SEC)
처리
  1) TTS 전에 음절 수로 길이를 추정해서 max_dur * MAX_TEMPO 를 넘으면 Length Agent로 먼저 줄인다.
  2) TTS 후 앞뒤 무음을 자른 실제 길이 d로
       d <= max_dur               -> 그대로 (원본보다 많이 짧으면 MIN_TEMPO까지 살짝 느리게)
       d <= max_dur * MAX_TEMPO   -> atempo로 빠르게
       그 외                      -> 대사 재작성 후 다시 TTS (MAX_LENGTH_REWRITE회), 끝까지 넘으면 MAX_TEMPO 적용 + overflow 표시
"""

from __future__ import annotations

import math
import os
import time
from typing import List, Optional

import soundfile as sf

import audio_utils
import config
from agents import dubbing_planner, length_agent


def choose_voice(speaker_label: Optional[str], plan: dict) -> str:
    if speaker_label and speaker_label in config.CHARACTER_VOICES:
        return config.CHARACTER_VOICES[speaker_label]
    gender = (plan.get("speaker") or {}).get("gender", "unknown")
    return config.DEFAULT_VOICES.get(gender, config.DEFAULT_VOICES["unknown"])


def _pace_override(est: float, target: float) -> Optional[str]:
    if target <= 0:
        return None
    r = est / target
    if r > 1.1:
        return "fast"
    if r < 0.6:
        return "slow"
    return None


def _max_units(text: str, ratio: float) -> int:
    return max(2, int(math.floor(audio_utils.count_units(text) * ratio)))


def dub_turn(
    turn: dict,
    next_start_ms: Optional[int],
    tts,
    out_dir: str,
    context_prev: List[str] = None,
    context_prev_ko: List[Optional[str]] = None,
    ref: Optional[dict] = None,
) -> dict:
    """
    턴 1개 더빙. turn: pipeline record["turns"][i] (tuid, text_en, text_ko, alignment, dubbing_plan).
    ref가 있으면 clone 모드(참조 클립), 없으면 preset 모드(프리셋 목소리 + instruct).
    """
    t0 = time.time()
    raw_dir = os.path.join(out_dir, "tts_raw")
    fit_dir = os.path.join(out_dir, "tts_fit")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(fit_dir, exist_ok=True)

    align_rec = turn["alignment"]
    uid = turn["tuid"]
    src_text = turn["text_en"]
    plan = turn.get("dubbing_plan") or dubbing_planner.DEFAULT_PLAN
    start_ms, end_ms = align_rec["start_ms"], align_rec["end_ms"]
    target = (end_ms - start_ms) / 1000
    slot = (next_start_ms - start_ms) / 1000 - config.NEXT_GAP_SEC if next_start_ms is not None else float("inf")
    max_dur = min(slot, target * config.DUR_TOLERANCE + config.DUR_EXTRA_SEC)
    if max_dur < 0.5 * target:  # 다음 대사와 겹쳐 있는 경우(동시 발화)는 원본 길이를 그대로 허용
        max_dur = target

    if ref is not None:
        voice = f"clone:{ref.get('ref_id')}"
    else:
        voice = choose_voice(align_rec.get("speaker_label"), plan)
    text = turn.get("text_ko") or src_text
    out = {
        "voice": voice, "speaker_id": align_rec.get("speaker_id"), "ref": ref,
        "target_dur": round(target, 3), "max_dur": round(max_dur, 3),
        "rewrites": [], "tts_attempts": [],
    }

    # 1) TTS 전 길이 추정 -> 너무 길면 먼저 줄이기
    n_rewrite = 0
    est = audio_utils.estimate_duration(text)
    while est > max_dur * config.MAX_TEMPO and n_rewrite < config.MAX_LENGTH_REWRITE:
        max_units = _max_units(text, max_dur / est)
        new_text = length_agent.shorten(src_text, text, max_units, context_prev, context_prev_ko)
        out["rewrites"].append({"stage": "pre_tts", "from": text, "to": new_text, "max_unitslables": max_units})
        n_rewrite += 1
        if new_text == text:
            break
        text = new_text
        est = audio_utils.estimate_duration(text)

    # 2) TTS -> 길이 확인 -> 필요하면 재작성 후 재생성
    while True:
        # clone(ICL) 모드는 가끔 종료 토큰을 놓치고 상한까지 이어 말한다 (참조 클립에 따라 반복적으로).
        # (a) 예상 길이 기반 토큰 상한 (b) 폭주하면 시드 변경 -> 차순위 참조 -> x-vector 순으로 재생성
        #     (재작성 횟수에는 안 셈). 정상 생성된 참조는 이후 재작성 시도에도 계속 쓴다.
        if ref is not None:
            plan_try = [(ref, config.TTS_SEED + k) for k in range(config.CLONE_RUNAWAY_RETRY + 1)]
            plan_try += [(alt, config.TTS_SEED) for alt in ref.get("alternatives", [])]
        else:
            plan_try = [(None, config.TTS_SEED)]
        for cur_ref, seed in plan_try:
            raw_path = os.path.join(raw_dir, f"{uid}_try{len(out['tts_attempts'])}.wav")
            if cur_ref is not None:
                instruct = None  # Base(clone) 모델은 instruct 미지원: 감정/운율은 참조 클립으로 전달
                cap = int((est * config.CLONE_MAX_DUR_FACTOR + config.CLONE_MAX_DUR_EXTRA_SEC)
                          * config.TTS_CODEC_HZ)
                res = tts.synthesize(text, raw_path, ref=cur_ref, seed=seed, max_new_tokens=cap)
            else:
                instruct = dubbing_planner.to_instruct(plan, _pace_override(est, target))
                res = tts.synthesize(text, raw_path, speaker=voice, instruct=instruct)
            if not res.get("ok"):
                out.update(status="tts_failed", error=res.get("error"))
                return out

            y, sr = sf.read(raw_path, dtype="float32")
            y = audio_utils.trim_silence(y, sr)
            d = len(y) / sr
            runaway = cur_ref is not None and d > est * config.CLONE_RUNAWAY_FACTOR + config.CLONE_MAX_DUR_EXTRA_SEC
            out["tts_attempts"].append({
                "text": text, "instruct": instruct, "est_dur": round(est, 3),
                "raw_dur": round(res["duration"], 3), "trimmed_dur": round(d, 3), "raw_path": raw_path,
                "spk_sim": res.get("spk_sim"), "seed": seed, "runaway": runaway,
                "ref_kind": (cur_ref or {}).get("kind"), "ref_id": (cur_ref or {}).get("ref_id"),
            })
            if not runaway:
                if cur_ref is not None and cur_ref is not ref:
                    out["ref_fallback_from"] = ref.get("ref_id")
                    ref = {**cur_ref, "alternatives": []}  # 이후 재작성 시도에도 정상 동작한 참조를 사용
                    out["ref"] = {**ref}
                    out["voice"] = f"clone:{ref.get('ref_id')}"
                break

        if d <= max_dur * config.MAX_TEMPO or n_rewrite >= config.MAX_LENGTH_REWRITE:
            break
        max_units = _max_units(text, max_dur / d * 0.95)
        new_text = length_agent.shorten(src_text, text, max_units, context_prev, context_prev_ko)
        out["rewrites"].append({"stage": "post_tts", "from": text, "to": new_text, "max_unitslables": max_units})
        n_rewrite += 1
        if new_text == text:
            break
        text = new_text
        est = audio_utils.estimate_duration(text)

    # 3) 속도 보정
    if d <= max_dur:
        tempo = 1.0
        if d < target * config.SLOW_DOWN_BELOW:
            tempo = max(config.MIN_TEMPO, d / (target * config.SLOW_DOWN_BELOW))
        fit_status = "ok"
    elif d <= max_dur * config.MAX_TEMPO:
        tempo = d / max_dur
        fit_status = "tempo"
    else:
        tempo = config.MAX_TEMPO
        fit_status = "overflow"

    trimmed_path = os.path.join(fit_dir, f"{uid}_trim.wav")
    fit_path = os.path.join(fit_dir, f"{uid}.wav")
    sf.write(trimmed_path, y, sr)
    audio_utils.change_tempo(trimmed_path, fit_path, tempo)
    os.remove(trimmed_path)

    final_dur = audio_utils.duration_sec(fit_path)
    out.update(
        status=fit_status, dub_text=text, tempo=round(tempo, 3), final_dur=round(final_dur, 3),
        dur_ratio=round(final_dur / target, 3) if target > 0 else None,
        start_ms=start_ms, wav_path=fit_path, spk_sim=out["tts_attempts"][-1].get("spk_sim"), seconds=round(time.time() - t0, 2),
    )
    return out
