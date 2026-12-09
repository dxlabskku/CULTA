"""
culture_news 형식(라벨 json + 영상) 클립 -> 번역 + 더빙 (언어 방향: --source-lang / --target-lang).

모델 로딩 횟수를 줄이기 위해 클립 단위가 아니라 단계 단위로 묶어서 돌린다.
  A+B (모든 클립) : 소스 분리(demucs) -> 라벨 기반 정렬 -> 번역 멀티에이전트 -> 턴 분할 -> Dubbing Planner
  C+D (모든 클립) : Qwen3-Omni 내리고 TTS 워커 1회 기동 -> TTS(preset 또는 clone) + 길이 맞추기 -> 합성

데이터 경로는 옵션으로, 작품은 --content 로 넣는다 (코드에 경로 없음).
사용 예:
  python run_culture.py --content contents/culture_news.json \
      --label-dir culture_news/label --video-dir culture_news/source --clips clips.txt
  ... --max-clips 2     # 시험 실행
  ... --stages ab       # 번역/계획까지만
clips.txt: 한 줄에 클립 id 하나 (label-dir/<id>.json, video-dir/<id>.mp4)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime

import content

if __name__ == "__main__":
    content.setup_from_argv()  # 작품 옵션을 먼저 읽는다 (config/에이전트 import 전에)

import audio_utils
import config
import culture_loader
import languages
import mixer
import models
import video_utils
from dubbing import dub_turn
from pipeline import run_pipeline_for_utterance, save_record
from ref_bank import RefBank
from tts_client import TTSClient


def parse_args():
    p = argparse.ArgumentParser(description=f"라벨(json) + 영상 {config.SOURCE_LANG}->{config.TARGET_LANG} 번역 + 더빙 (culture_news 형식)")
    content.add_args(p)
    p.add_argument("--label-dir", required=True, help="라벨 json 폴더 (<클립id>.json)")
    p.add_argument("--video-dir", required=True, help="영상 폴더 (<클립id>.mp4)")
    p.add_argument("--clips", required=True, help="클립 id 목록 파일 (한 줄에 하나, 예: KNE_09372)")
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--stages", choices=["ab", "all"], default="all")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--keep-media", action="store_true")
    return p.parse_args()


def stage_ab(clip_id, work_dir, out_root, keep_media, loader=None, prev_tr=None, ep_name=None):
    """prev_tr: 앞 구간(청크)의 번역 {uid: 번역}. 넘기면 이어서 문맥으로 쓰고 이번 번역도 여기에 추가한다.
    ep_name: 결과 폴더 이름 (기본 clip_id)."""
    utts, align_res, label = loader() if loader else culture_loader.load_clip(clip_id)
    s, e = utts[0].season, utts[0].episode
    tag = ep_name or clip_id
    ep_dir = os.path.join(out_root, ep_name or clip_id)
    os.makedirs(ep_dir, exist_ok=True)
    video_path = video_utils.find_video_file(s, e)
    t0 = time.time()
    vocals_path, bg_path = audio_utils.separate_episode(video_path, s, e)
    with open(os.path.join(ep_dir, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump({u.uid: {"text": u.text, **align_res[u.uid]} for u in utts}, f, ensure_ascii=False, indent=2)
    print(f"[{tag}] A. 소스 분리/라벨 정렬 ({time.time() - t0:.1f}s): 발화 {len(utts)}개, "
          f"화자 {len({t.get('speaker_label') for r in align_res.values() for t in r['turns']})}명")

    records = []
    prev_tr = {} if prev_tr is None else prev_tr
    per_utt_dir = os.path.join(ep_dir, config.PER_UTTERANCE_DIR_NAME)
    for i, utt in enumerate(utts):
        t1 = time.time()
        rec = run_pipeline_for_utterance(
            utt, work_dir=work_dir, keep_media=keep_media, prev_translations=prev_tr,
            align_rec=align_res[utt.uid], vocals_path=vocals_path,
        )
        if rec.get("final_translation") and not rec.get("error"):
            prev_tr[utt.uid] = rec["final_translation"]
        save_record(rec, per_utt_dir)
        records.append(rec)
        print(f"[{tag}] B. [{i + 1}/{len(utts)}] {'ERR' if rec.get('error') else 'OK '} {utt.uid} "
              f"{align_res[utt.uid]['status']:7s} ({time.time() - t1:.1f}s, retry={rec.get('retry_count', 0)}) "
              f"SRC: {utt.text[:30]!r} -> TGT: {str(rec.get('final_translation'))[:70]!r}")
    return {"clip": clip_id, "utts": utts, "align": align_res, "records": records, "vocals": vocals_path,
            "bg": bg_path, "video": video_path, "ep_dir": ep_dir, "season": s, "episode": e,
            "per_utt_dir": per_utt_dir}


def next_turn_starts(utts, align_res):
    seq = [t for u in utts if align_res[u.uid]["status"] == "aligned"
           for t in align_res[u.uid]["turns"] if t.get("start_ms") is not None]
    seq_keys = [(u.uid, t["turn_idx"]) for u in utts if align_res[u.uid]["status"] == "aligned"
                for t in align_res[u.uid]["turns"] if t.get("start_ms") is not None]
    return {k: (seq[i + 1]["start_ms"] if i + 1 < len(seq) else None) for i, k in enumerate(seq_keys)}


def stage_cd(st, tts, crop=False, mix=True):
    """crop: 더빙한 구간만 잘라서 영상으로. mix=False: TTS까지만 하고 합성은 건너뜀 (청크 실행 후 한 번에 합성)."""
    tag, ep_dir, records, utts = st["clip"], st["ep_dir"], st["records"], st["utts"]
    next_starts = next_turn_starts(utts, st["align"])
    bank = None
    if config.VOICE_MODE == "clone":
        plans = {t["tuid"]: t["dubbing_plan"] for r in records for t in r.get("turns", []) if t.get("dubbing_plan")}
        acoustics = {t["tuid"]: t["acoustics"] for r in records for t in r.get("turns", []) if t.get("acoustics")}
        bank = RefBank(utts, st["align"], st["vocals"], st["bg"], ep_dir, st["season"], st["episode"], plans, acoustics)
        with open(os.path.join(ep_dir, "ref_bank.json"), "w", encoding="utf-8") as f:
            json.dump({"speakers": bank.summary(), "pools": bank.pools}, f, ensure_ascii=False, indent=2)

    for utt, rec in zip(utts, records):
        ctx_src = list(utt.context_prev)
        ctx_tgt = list(rec.get("context_prev_ko") or [None] * len(ctx_src))
        for turn in rec.get("turns", []):
            a = turn["alignment"] or {}
            if rec["alignment"]["status"] != "aligned" or a.get("start_ms") is None:
                turn["dubbing"] = {"status": "skipped", "reason": "not_dubbed(absent/foreign)"}
            elif rec.get("error") or not turn.get("text_ko"):
                turn["dubbing"] = {"status": "skipped", "reason": "translation_error"}
            else:
                ref = bank.select(turn["tuid"], a.get("speaker_id"), turn.get("dubbing_plan"),
                                  turn.get("acoustics")) if bank is not None else None
                d = dub_turn(turn, next_starts.get((utt.uid, turn["turn_idx"])), tts, ep_dir,
                             ctx_src[-config.NUM_CONTEXT_UTTERANCES:], ctx_tgt[-config.NUM_CONTEXT_UTTERANCES:], ref)
                turn["dubbing"] = d
                if d.get("status") == "tts_failed":
                    print(f"[{tag}] C. {turn['tuid']} TTS 실패: {d.get('error')}")
                else:
                    r = d.get("ref") or {}
                    print(f"[{tag}] C. {turn['tuid']} {d['status']:8s} ref={r.get('kind', '-')} "
                          f"target={d['target_dur']:.2f}s final={d.get('final_dur', 0):.2f}s tempo={d.get('tempo', 0)} "
                          f"rw={len(d['rewrites'])} | {d.get('dub_text', '')[:60]!r}")
            ctx_src.append(turn["text_en"])
            ctx_tgt.append(turn.get("text_ko"))
        save_record(rec, st["per_utt_dir"])

    items = []
    for rec in records:
        for turn in rec.get("turns", []):
            d = turn.get("dubbing") or {}
            if d.get("wav_path"):
                items.append({"uid": turn["tuid"], "start_ms": d["start_ms"], "end_ms": turn["alignment"]["end_ms"],
                              "wav_path": d["wav_path"], "final_dur": d["final_dur"], "dub_text": d["dub_text"]})
    mix_out = None
    if items and mix:
        clip_start, clip_end = 0.0, None
        if crop:  # 원본 run.py 의 구간 실행과 같은 방식
            clip_start = max(min(it["start_ms"] for it in items) / 1000 - config.CLIP_PAD_SEC, 0.0)
            clip_end = max(max(it["end_ms"] / 1000, it["start_ms"] / 1000 + it["final_dur"]) for it in items) + config.CLIP_PAD_SEC
        mix_out = mixer.mix(items, st["vocals"], st["bg"], st["video"], ep_dir, clip_start, clip_end)
        srt_en = os.path.join(ep_dir, f"dubbed_{languages.TARGET.code}.srt")  # dubbed_<번역 언어 코드>.srt
        mixer.write_srt(items, srt_en, clip_start)
        mix_out["video_sub"] = mixer.burn_subtitles(mix_out["video"], srt_en, os.path.join(ep_dir, "dubbed_sub.mp4"))
        print(f"[{tag}] D. 합성 완료: {mix_out['video']} (자막본: {mix_out['video_sub']})")
    for rec in records:
        rec["mix"] = mix_out
        save_record(rec, st["per_utt_dir"])
    return mix_out


def write_summary(states, out_root):
    path = os.path.join(out_root, "translations.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "uid", "start_s", "end_s", "source_text", "translation", "dub_text", "final_pass",
                    "retries", "dub_status", "target_dur", "final_dur", "tempo", "cultural_elements"])
        for st in states:
            for rec in st["records"]:
                ca = (rec["attempts"][-1].get("cultural_agent") or {}) if rec.get("attempts") else {}
                els = "; ".join(f"{e.get('element')} -> {e.get('suggested_rendering')}"
                                for e in ca.get("cultural_elements", []) if isinstance(e, dict))
                for t in rec.get("turns") or [{}]:
                    d = t.get("dubbing") or {}
                    a = t.get("alignment") or {}
                    w.writerow([st["clip"], rec["uid"], (a.get("start_ms") or 0) / 1000, (a.get("end_ms") or 0) / 1000,
                                rec["source_text"], rec["final_translation"], d.get("dub_text", ""), rec["final_pass"],
                                rec["retry_count"], d.get("status", ""), d.get("target_dur", ""),
                                d.get("final_dur", ""), d.get("tempo", ""), els])
    return path


def main():
    args = parse_args()
    config.CULTURE_LABEL_DIR, config.CULTURE_VIDEO_DIR = os.path.abspath(args.label_dir), os.path.abspath(args.video_dir)
    clips = culture_loader.read_clip_list(args.clips)
    if args.max_clips:
        clips = clips[:args.max_clips]
    run_id = datetime.now().strftime(f"{content.NAME}_%Y%m%d_%H%M%S")
    out_root = args.output_dir or os.path.join(config.OUTPUT_ROOT, run_id)
    work_dir = os.path.join(out_root, "_media_tmp")
    os.makedirs(work_dir, exist_ok=True)
    print(f"[run] 클립 {len(clips)}개, 결과: {out_root}")

    t0 = time.time()
    states = []
    for c in clips:
        try:
            states.append(stage_ab(c, work_dir, out_root, args.keep_media))
        except Exception as ex:  # 한 클립 실패가 전체를 막지 않도록
            import traceback
            print(f"[{c}] A/B 실패: {ex}\n{traceback.format_exc()}")
    print(f"[run] A+B 완료 ({time.time() - t0:.0f}s)")
    write_summary(states, out_root)

    if args.stages == "all" and states:
        models.unload_omni()
        t1 = time.time()
        tts = TTSClient(os.path.join(out_root, "tts_worker.log"))
        try:
            for st in states:
                try:
                    stage_cd(st, tts)
                except Exception as ex:
                    import traceback
                    print(f"[{st['clip']}] C/D 실패: {ex}\n{traceback.format_exc()}")
        finally:
            tts.close()
        print(f"[run] C+D 완료 ({time.time() - t1:.0f}s)")

    print(f"[run] 번역 요약: {write_summary(states, out_root)}")
    print(f"[run] 총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
