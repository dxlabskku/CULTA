"""
전체 파이프라인 오케스트레이션.

단계 (발화 단위, 이 파일):
 1. Translator Agent (EXAONE) : 현재 발화 + 과거 발화 5개 -> 1차 번역
 2. Visual Agent (Qwen3-Omni) + Cultural Agent (EXAONE) : 시청각 특징/문화적 조정 요소 추출
 3. Refinement Agent (EXAONE) : 1차 번역을 수정할지 판단 -> 2차 번역
 4. Reviewer Agent (EXAONE) : 2차 번역 평가 -> fail 이면 1회 재시도, 그래도 fail이면 2차 번역을 최종으로 사용
 5. Turn Splitter (EXAONE) : 한 행에 여러 화자 턴("-A -B")이 있으면 최종 번역을 턴별로 나눔
 6. Dubbing Planner (Qwen3-Omni) : 턴마다 원본 보컬 + 턴 구간 프레임 3장 + 측정 운율 -> 연기 분석 JSON
    (clone 모드에서는 참조 클립 선택의 감정 기준, preset 모드에서는 TTS instruct)

영상/오디오 구간은 CSV 시간이 아니라 align.py로 재정렬한 시간을 사용한다.
영상에 없는 대사(status=absent)는 번역만 하고(다음 대사 문맥용) 시청각 분석/더빙은 건너뛴다.
TTS / 길이 맞추기 / 합성은 run.py에서 에피소드 단위로 이어서 수행한다 (dubbing.py, mixer.py).

각 발화의 전체 중간 산출물 + 단계별 소요시간(초)을 JSON으로 저장합니다.
"""

from __future__ import annotations

import json
import re
import os
import shutil
import time
import traceback
from dataclasses import asdict
from typing import Optional

import audio_utils
import config
import video_utils
from data_loader import Utterance, turn_uid
from agents import (
    cultural_agent, dubbing_planner, refinement_agent, reviewer_agent, translator_agent, turn_splitter, visual_agent,
)

# 정렬된 발화 구간 앞뒤로 붙이는 여유 (프레임/오디오 추출용)
MEDIA_PAD_MS = 200


class Timer:
    """with 블록으로 감싼 구간의 소요 시간을 초 단위로 기록."""

    def __init__(self, store: dict, key: str):
        self.store = store
        self.key = key

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.store[self.key] = round(time.time() - self._t0, 4)
        return False  # 예외는 그대로 전파


def run_pipeline_for_utterance(
    utt: Utterance,
    work_dir: str,
    keep_media: bool = False,
    prev_translations: Optional[dict] = None,
    align_rec: Optional[dict] = None,
    vocals_path: Optional[str] = None,
) -> dict:
    """단일 발화에 대해 번역 4단계 + Dubbing Planner를 실행하고 결과 dict를 반환."""
    aligned = bool(align_rec and align_rec.get("status") == "aligned")
    timing = {}

    # 과거 발화별 기존 최종 번역 (uid -> ko). 이번 실행에서 번역되지 않은 발화는 None.
    n_ctx = len(utt.context_prev)
    context_prev_ko = []
    for k in range(n_ctx):
        j = utt.index_in_episode - n_ctx + k
        prev_uid = f"s{utt.season:02d}e{utt.episode:02d}_u{j:04d}"
        context_prev_ko.append((prev_translations or {}).get(prev_uid))

    record = {
        "uid": utt.uid,
        "season": utt.season,
        "episode": utt.episode,
        "index_in_episode": utt.index_in_episode,
        "eng_start_ms": utt.eng_start_ms,
        "eng_end_ms": utt.eng_end_ms,
        "source_text": utt.text,
        "context_prev": utt.context_prev,
        "context_prev_ko": context_prev_ko,
        "alignment": align_rec,
        "attempts": [],
        "final_translation": None,
        "final_pass": None,
        "retry_count": 0,
        "turn_split_method": None,
        "turns": [],  # 화자 턴별 {text_en, text_ko, alignment, acoustics, dubbing_plan, dubbing}
        "error": None,
        "timing": timing,
    }

    total_t0 = time.time()

    # --- 미디어(프레임/오디오) 추출 : 재시도해도 영상 구간은 동일하므로 1회만 수행 ---
    # 영상에 없는 대사는 미디어 없이 텍스트만으로 번역한다.
    media = None
    if aligned:
        try:
            with Timer(timing, "media_extraction"):
                media = video_utils.get_utterance_media(
                    season=utt.season,
                    episode=utt.episode,
                    start_ms=max(align_rec["start_ms"] - MEDIA_PAD_MS, 0),
                    end_ms=align_rec["end_ms"] + MEDIA_PAD_MS,
                    uid=utt.uid,
                    work_dir=work_dir,
                )
        except Exception as e:
            record["error"] = f"media_extraction_failed: {e}"
            timing["total"] = round(time.time() - total_t0, 4)
            return record

    attempt = 0
    prev_attempt_translation = None
    reviewer_feedback = None
    final_translation = None
    final_pass = None

    while True:
        attempt_record = {"attempt": attempt, "timing": {}}
        at = attempt_record["timing"]

        try:
            # 1) Translator Agent
            with Timer(at, "translate_v1"):
                translate_out = translator_agent.translate(
                    utt.text, utt.context_prev,
                    prev_attempt=prev_attempt_translation, reviewer_feedback=reviewer_feedback,
                )
            attempt_record["context_analysis"] = translate_out.get("context_analysis", "")
            attempt_record["translation_v1"] = translate_out.get("translation", utt.text)
            translation_v1 = attempt_record["translation_v1"]

            # 2) Visual Agent + Cultural Agent
            with Timer(at, "visual_agent"):
                if media is not None:
                    visual_out = visual_agent.analyze(utt.text, media.frame_paths, media.audio_path)
                else:
                    visual_out = {"visual_features": "", "audio_features": "", "speaker_gender": "unknown",
                                  "speaker_age": "unknown", "_skipped": "not_in_video"}
            attempt_record["visual_agent"] = visual_out

            with Timer(at, "cultural_agent"):
                cultural_out = cultural_agent.analyze(utt.text, visual_out, utt.context_prev)
            attempt_record["cultural_agent"] = cultural_out

            # 3) Refinement Agent
            with Timer(at, "refinement_agent"):
                refine_out = refinement_agent.refine(
                    utt.text, translation_v1, visual_out, cultural_out, utt.context_prev,
                    context_prev_ko=context_prev_ko, reviewer_feedback=reviewer_feedback,
                )
            attempt_record["refinement_agent"] = refine_out
            translation_v2 = refine_out.get("translation", translation_v1)

            # 4) Reviewer Agent
            with Timer(at, "reviewer_agent"):
                review_out = reviewer_agent.review(
                    utt.text, translation_v2, utt.context_prev,
                    context_prev_ko=context_prev_ko,
                )
            attempt_record["reviewer_agent"] = review_out

            attempt_record["timing"]["attempt_total"] = round(sum(v for v in at.values()), 4)
            record["attempts"].append(attempt_record)

            final_translation = translation_v2
            final_pass = bool(review_out.get("pass", True))

        except Exception as e:
            attempt_record["error"] = f"{e}\n{traceback.format_exc()}"
            record["attempts"].append(attempt_record)
            record["error"] = str(e)
            final_translation = final_translation or utt.text  # 최후 방어
            final_pass = False
            break

        if final_pass or attempt >= config.MAX_RETRY:
            break
        prev_attempt_translation = final_translation
        reviewer_feedback = review_out.get("feedback", "")
        attempt += 1
        record["retry_count"] = attempt

    # 5) 화자 턴 분할 : 한 행에 여러 화자가 있으면 ("-A -B") 번역문도 턴별로 나눈다
    turns_en = utt.turns
    if len(turns_en) == 1 and final_translation:
        # 단일 화자 행에 붙은 턴 대시 제거 ("-아니. -가버려." -> "아니. 가버려.")
        final_translation = re.sub(r"(?:^|\s)-\s*(?=[^\s-])", " ", final_translation).strip()
    record["final_translation"] = final_translation
    record["final_pass"] = final_pass

    align_turns = (align_rec or {}).get("turns") or [{} for _ in turns_en]
    try:
        with Timer(timing, "turn_split"):
            split_out = turn_splitter.split(utt.text, turns_en, final_translation or utt.text, utt.context_prev)
    except Exception as e:
        split_out = {"turns": [final_translation or utt.text] + [""] * (len(turns_en) - 1),
                     "method": f"error: {e}"}
    record["turn_split_method"] = split_out["method"]
    record["turns"] = []
    for ti, en in enumerate(turns_en):
        record["turns"].append({
            "turn_idx": ti, "tuid": turn_uid(utt.uid, ti), "text_en": en,
            "text_ko": split_out["turns"][ti] if ti < len(split_out["turns"]) else "",
            "alignment": align_turns[ti] if ti < len(align_turns) else {},
            "acoustics": None, "dubbing_plan": None, "dubbing": None,
        })

    # 6) Dubbing Planner (턴 단위) : 턴 구간의 원본 보컬로 운율 측정 + 연기 지시
    vocals_clips = []
    if aligned and media is not None and vocals_path and not record["error"]:
        vocals_clips = plan_turns(record, utt, media.video_path, vocals_path, work_dir)

    timing["total"] = round(time.time() - total_t0, 4)

    if not keep_media:
        if media is not None:
            for p in media.frame_paths:
                _safe_remove(p)
            if media.audio_path:
                _safe_remove(media.audio_path)
        for p in vocals_clips:
            _safe_remove(p)

    return record


def plan_turns(record: dict, utt: Utterance, video_path: str, vocals_path: str, work_dir: str) -> list:
    """턴마다 운율 측정 + 턴 구간 프레임 3장 + Dubbing Planner. 만든 임시 파일 경로 목록을 반환.
    (chaewon dub_v2 pipeline.plan_turns 와 같은 동작. 발화 전체 프레임을 쓰면 다른 화자 얼굴이 섞인다.)"""
    timing = record.setdefault("timing", {})
    tmp_files = []
    turns_en = [t["text_en"] for t in record["turns"]]
    try:
        with Timer(timing, "dubbing_planner"):
            for t in record["turns"]:
                a = t["alignment"]
                if not a or a.get("start_ms") is None or not t["text_ko"]:
                    continue
                clip = audio_utils.slice_to_file(
                    vocals_path, a["start_ms"], a["end_ms"],
                    os.path.join(work_dir, "vocals", f"{t['tuid']}_vocals.wav"),
                )
                tmp_files.append(clip)
                t["frame_paths"] = video_utils.extract_frames(
                    video_path, a["start_ms"], a["end_ms"], os.path.join(work_dir, "frames"), t["tuid"],
                )
                tmp_files.extend(t["frame_paths"])
                speech_dur = (a["end_ms"] - a["start_ms"]) / 1000
                t["acoustics"] = audio_utils.measure_prosody(clip, t["text_en"], speech_dur)
                ctx = list(utt.context_prev) + turns_en[:t["turn_idx"]]
                t["dubbing_plan"] = dubbing_planner.plan(
                    t["text_en"], t["text_ko"], t["frame_paths"], clip, t["acoustics"], ctx,
                )
    except Exception as e:
        record["error"] = f"dubbing_planner_failed: {e}"
    return tmp_files


def _safe_remove(path: Optional[str]):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def save_record(record: dict, per_utterance_dir: str, summary_jsonl_path: Optional[str] = None):
    """per-utterance JSON 저장. summary_jsonl_path를 주면 summary.jsonl에도 한 줄 추가."""
    os.makedirs(per_utterance_dir, exist_ok=True)
    out_path = os.path.join(per_utterance_dir, f"{record['uid']}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    if summary_jsonl_path:
        with open(summary_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
