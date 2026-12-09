"""
CLI 실행 스크립트 (번역 -> 더빙 end-to-end).

에피소드마다 4단계로 진행한다 (GPU 메모리를 단계별로 나눠 쓰기 위해).
  A. 정렬     : demucs 소스 분리 + Whisper 단어 타임스탬프 + 내장 자막으로 CSV 대사 시간 재정렬 (에피소드 캐시)
               한 행의 "-A -B" 화자 턴별 시간 + 턴 단위 화자 임베딩 클러스터링 (speaker_cluster.py)
  B. 번역/계획 : 번역 멀티에이전트 + 턴 분할 + 턴별 Dubbing Planner (EXAONE + Qwen3-Omni)
  C. TTS      : Qwen3-Omni를 내리고 TTS 워커(.tts_venv)를 띄워 턴마다 생성 + 길이 맞추기
               (clone 모드: 화자별 참조 클립 중 감정/운율이 가장 가까운 것으로 보이스 클론, ref_bank.py)
  D. 합성     : 배경음 + 원본 보컬(더빙 구간 제거) + 더빙 -> dubbed.mp4

데이터 경로와 작품은 옵션으로 넣는다 (코드에 경로 없음).
  --content contents/friends.json : 작품 (또는 --title/--genre)
  --video-root DIR : 시즌별 영상 폴더(DIR/Friends_Season_{n}/...1x01...mp4)가 있는 곳
  --csv-path FILE  : --source csv 일 때 자막 csv

사용 예 (chaewon_gpu env):
  # 특정 구간만 (에피소드 내 18~23번째 발화, 0-base, 둘 다 포함) -> 해당 구간 클립 mp4
  CUDA_VISIBLE_DEVICES=1 python run.py --content contents/friends.json --video-root Friends/video \
      --season 1 --episode 1 --from 18 --to 23

  # 에피소드 전체 -> 전체 길이 mp4
  CUDA_VISIBLE_DEVICES=1 python run.py --season 1 --episode 1

  # 미디어(프레임/오디오) 파일을 지우지 않고 보존 (디버깅용)
  python run.py --season 1 --episode 1 --limit 20 --keep-media
"""

from __future__ import annotations

import content

if __name__ == "__main__":
    content.setup_from_argv()  # 작품 옵션을 먼저 읽는다 (config/에이전트 import 전에)

import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter, OrderedDict
from datetime import datetime

import align
import audio_utils
import config
import languages
import mixer
import models
import speaker_cluster
import video_utils
from data_loader import load_utterances, load_utterances_from_srt
from dubbing import dub_turn
from pipeline import run_pipeline_for_utterance, save_record
from ref_bank import RefBank
from tts_client import TTSClient


def parse_args():
    p = argparse.ArgumentParser(description="원문->번역 언어 번역 + 더빙 (--source-lang/--target-lang, 기본 en->ko) 멀티에이전트 파이프라인 (에피소드 영상 폴더 입력)")
    content.add_args(p)
    p.add_argument("--video-root", required=True, help="시즌별 영상 폴더가 있는 경로 (<root>/Friends_Season_{n}/)")
    p.add_argument("--season", type=int, default=None, help="시즌 번호 (예: 1). 미지정 시 전체 시즌")
    p.add_argument("--episode", type=int, default=None, help="에피소드 번호 (season과 함께 사용)")
    p.add_argument("--limit", type=int, default=None, help="처리할 발화 개수 상한 (테스트용, 예: 20)")
    p.add_argument("--from", dest="from_idx", type=int, default=None, help="처리 시작 발화 순번 (에피소드 내 index_in_episode, 0-base, 포함)")
    p.add_argument("--to", dest="to_idx", type=int, default=None, help="처리 종료 발화 순번 (에피소드 내 index_in_episode, 0-base, 포함)")
    p.add_argument("--source", choices=["srt", "csv"], default="srt",
                   help="대사 원본. srt: mkv 내장 자막 cue (영상 기준 시간, --season/--episode 필수), "
                        "csv: friends_eng_all.csv (판본이 달라 일부 대사가 영상과 매칭되지 않음)")
    p.add_argument("--csv-path", type=str, default=None, help="자막 csv 경로 (--source csv 일 때 필수)")
    p.add_argument("--output-dir", type=str, default=None, help="결과 저장 루트 (미지정 시 outputs/<run_id>)")
    p.add_argument("--work-dir", type=str, default=None, help="프레임/오디오 임시 저장 경로")
    p.add_argument("--keep-media", action="store_true", help="추출한 프레임/오디오 파일을 삭제하지 않고 보존")
    return p.parse_args()


def make_run_id(args) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    scope = "all"
    if args.season is not None and args.episode is not None:
        scope = f"s{args.season:02d}e{args.episode:02d}"
    elif args.season is not None:
        scope = f"s{args.season:02d}"
    limit_tag = f"_limit{args.limit}" if args.limit else ""
    range_tag = ""
    if args.from_idx is not None or args.to_idx is not None:
        range_tag = f"_from{args.from_idx or 0}to{args.to_idx if args.to_idx is not None else 'end'}"
    return f"{ts}_{scope}_{args.source}{range_tag}{limit_tag}"


def load_episode_utterances(args, season, episode, limit=None, from_idx=None, to_idx=None) -> list:
    if args.source == "csv":
        return load_utterances(csv_path=args.csv_path, season=season, episode=episode,
                               limit=limit, from_idx=from_idx, to_idx=to_idx)
    video_path = video_utils.find_video_file(season, episode)
    srt_path = align.embedded_srt_path(video_path, season, episode)
    if srt_path is None:
        raise SystemExit(f"[run] {video_path} 에 내장 자막 트랙이 없습니다. --source csv 로 실행하세요.")
    return load_utterances_from_srt(srt_path, season, episode, limit=limit, from_idx=from_idx, to_idx=to_idx)


def run_episode(season, episode, utts, args, output_root, per_utterance_dir, work_dir) -> list:
    tag = f"s{season:02d}e{episode:02d}"
    ep_dir = os.path.join(output_root, tag)
    os.makedirs(ep_dir, exist_ok=True)
    partial = args.from_idx is not None or args.to_idx is not None or args.limit is not None

    # ---------------- A. 정렬 + 화자 구분 ----------------
    t0 = time.time()
    episode_all = load_episode_utterances(args, season, episode)
    video_path = video_utils.find_video_file(season, episode)
    vocals_path, bg_path = audio_utils.separate_episode(video_path, season, episode)
    align_res = align.align_episode(episode_all, video_path, vocals_path)
    models.unload_asr()
    spk_info = speaker_cluster.cluster_episode(episode_all, align_res, vocals_path, season, episode)
    with open(os.path.join(ep_dir, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump({u.uid: {"text": u.text, **align_res[u.uid]} for u in episode_all}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ep_dir, "speakers.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in spk_info.items() if k != "centroids"}, f, ensure_ascii=False, indent=2)
    st = Counter(r["status"] for r in align_res.values())
    n_multi = sum(1 for u in episode_all if len(u.turns) > 1)
    main_spk = sorted(spk_info["speakers"].items(), key=lambda x: -x[1]["total_sec"])[:8]
    print(f"[{tag}] A. 정렬 완료 ({time.time() - t0:.1f}s): aligned={st['aligned']} absent={st['absent']} / "
          f"{len(episode_all)} (다중 화자 행 {n_multi})")
    print(f"[{tag}] A. 화자 클러스터 {len(spk_info['speakers'])}개, 주요: "
          + ", ".join(f"{k}({v['n_turns']}턴/{v['total_sec']:.0f}s)" for k, v in main_spk))

    # ---------------- B. 번역 + 턴 분할 + Dubbing Planner ----------------
    records = []
    prev_translations = {}  # uid -> 최종 한국어 번역 (Refinement/Reviewer/Length 문맥용)
    for i, utt in enumerate(utts):
        t1 = time.time()
        rec = run_pipeline_for_utterance(
            utt, work_dir=work_dir, keep_media=args.keep_media, prev_translations=prev_translations,
            align_rec=align_res[utt.uid], vocals_path=vocals_path,
        )
        if rec.get("final_translation") and not rec.get("error"):
            prev_translations[utt.uid] = rec["final_translation"]
        save_record(rec, per_utterance_dir)  # 중간 저장 (C 단계 후 덮어씀)
        records.append(rec)
        status = "OK " if not rec.get("error") else "ERR"
        turn_tag = f" turns={len(rec['turns'])}({rec.get('turn_split_method')})" if len(rec.get("turns", [])) > 1 else ""
        print(
            f"[{tag}] B. [{i+1}/{len(utts)}] {status} {utt.uid} {align_res[utt.uid]['status']:7s} "
            f"({time.time() - t1:.1f}s, retry={rec.get('retry_count', 0)}){turn_tag} "
            f"EN: {utt.text[:40]!r} -> KO: {str(rec.get('final_translation'))[:40]!r}"
        )

    # ---------------- C. TTS (보이스 클론) + 길이 맞추기 ----------------
    models.unload_omni()
    next_starts = align.next_turn_starts(episode_all, align_res)
    bank = None
    if config.VOICE_MODE == "clone":
        t2 = time.time()
        plans = {t["tuid"]: t["dubbing_plan"] for r in records for t in r.get("turns", []) if t.get("dubbing_plan")}
        acoustics = {t["tuid"]: t["acoustics"] for r in records for t in r.get("turns", []) if t.get("acoustics")}
        bank = RefBank(episode_all, align_res, vocals_path, bg_path, ep_dir, season, episode, plans, acoustics)
        with open(os.path.join(ep_dir, "ref_bank.json"), "w", encoding="utf-8") as f:
            json.dump({"speakers": bank.summary(), "pools": bank.pools}, f, ensure_ascii=False, indent=2)
        print(f"[{tag}] C. 참조 클립 뱅크 ({time.time() - t2:.1f}s): 후보가 있는 화자 {len(bank.pools)}개")

    tts = TTSClient(os.path.join(ep_dir, "tts_worker.log"))
    try:
        for utt, rec in zip(utts, records):
            ctx_en = list(utt.context_prev)
            ctx_ko = list(rec.get("context_prev_ko") or [None] * len(ctx_en))
            for turn in rec.get("turns", []):
                a = turn["alignment"] or {}
                if rec["alignment"]["status"] != "aligned" or a.get("start_ms") is None:
                    turn["dubbing"] = {"status": "skipped", "reason": "not_in_video"}
                elif rec.get("error") or not turn.get("text_ko"):
                    turn["dubbing"] = {"status": "skipped", "reason": "translation_error"}
                else:
                    ref = None
                    if bank is not None:
                        ref = bank.select(turn["tuid"], a.get("speaker_id"), turn.get("dubbing_plan"),
                                          turn.get("acoustics"))
                    d = dub_turn(turn, next_starts.get((utt.uid, turn["turn_idx"])), tts, ep_dir,
                                 ctx_en[-config.NUM_CONTEXT_UTTERANCES:], ctx_ko[-config.NUM_CONTEXT_UTTERANCES:], ref)
                    turn["dubbing"] = d
                    if d.get("status") == "tts_failed":
                        print(f"[{tag}] C. {turn['tuid']} TTS 실패: {d.get('error')}")
                    else:
                        r = d.get("ref") or {}
                        print(
                            f"[{tag}] C. {turn['tuid']} {d['status']:8s} {str(a.get('speaker_id')):8s} "
                            f"ref={r.get('kind', '-')}:{r.get('ref_id', d['voice'])} spk_sim={d.get('spk_sim')} "
                            f"target={d['target_dur']:.2f}s final={d.get('final_dur', 0):.2f}s tempo={d.get('tempo', 0)} "
                            f"rewrites={len(d['rewrites'])} | {d.get('dub_text', '')[:40]!r}"
                        )
                ctx_en.append(turn["text_en"])
                ctx_ko.append(turn.get("text_ko"))
            rec["timing"]["dubbing"] = round(sum((t.get("dubbing") or {}).get("seconds") or 0
                                                 for t in rec.get("turns", [])), 2) or None
    finally:
        tts.close()

    # ---------------- D. 합성 ----------------
    items = []
    for rec in records:
        for turn in rec.get("turns", []):
            d = turn.get("dubbing") or {}
            if d.get("wav_path"):
                items.append({
                    "uid": turn["tuid"], "start_ms": d["start_ms"], "end_ms": turn["alignment"]["end_ms"],
                    "wav_path": d["wav_path"], "final_dur": d["final_dur"], "dub_text": d["dub_text"],
                })
    mix_out = None
    if items:
        if partial:
            clip_start = max(min(it["start_ms"] for it in items) / 1000 - config.CLIP_PAD_SEC, 0.0)
            clip_end = max(max(it["end_ms"] / 1000, it["start_ms"] / 1000 + it["final_dur"]) for it in items) + config.CLIP_PAD_SEC
        else:
            clip_start, clip_end = 0.0, None
        mix_out = mixer.mix(items, vocals_path, bg_path, video_path, ep_dir, clip_start, clip_end)
        srt_ko = os.path.join(ep_dir, f"dubbed_{languages.TARGET.code}.srt")
        mixer.write_srt(items, srt_ko, clip_start)
        mix_out["video_sub"] = mixer.burn_subtitles(mix_out["video"], srt_ko,
                                                    os.path.join(ep_dir, "dubbed_sub.mp4"))
        print(f"[{tag}] D. 합성 완료: {mix_out['video']} (번역 자막: {mix_out['video_sub']})")
    for rec in records:
        rec["mix"] = mix_out
    return records


def main():
    args = parse_args()
    config.DATA_ROOT = os.path.abspath(args.video_root)
    if args.source == "csv" and not args.csv_path:
        raise SystemExit("[run] --source csv 는 --csv-path 를 지정해야 합니다.")
    run_id = make_run_id(args)

    output_root = args.output_dir or os.path.join(config.OUTPUT_ROOT, run_id)
    per_utterance_dir = os.path.join(output_root, config.PER_UTTERANCE_DIR_NAME)
    summary_jsonl_path = os.path.join(output_root, config.SUMMARY_JSONL_NAME)
    summary_csv_path = os.path.join(output_root, config.SUMMARY_CSV_NAME)
    run_meta_path = os.path.join(output_root, config.RUN_META_NAME)
    work_dir = args.work_dir or os.path.join(output_root, "_media_tmp")

    os.makedirs(output_root, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    # 이전 실행의 summary.jsonl이 이어붙지 않도록 초기화
    open(summary_jsonl_path, "w", encoding="utf-8").close()

    if args.source == "srt" and (args.season is None or args.episode is None):
        raise SystemExit("[run] --source srt 는 --season 과 --episode 를 지정해야 합니다.")
    utterances = load_episode_utterances(args, args.season, args.episode, limit=args.limit,
                                         from_idx=args.from_idx, to_idx=args.to_idx)
    print(
        f"[run] 대상 발화 수: {len(utterances)}  (source={args.source}, "
        f"season={args.season}, episode={args.episode}, from={args.from_idx}, to={args.to_idx}, limit={args.limit})"
    )
    print(f"[run] 결과 저장 경로: {output_root}")

    groups = OrderedDict()
    for u in utterances:
        groups.setdefault((u.season, u.episode), []).append(u)

    run_t0 = time.time()
    all_records = []
    for (s, e), utts in groups.items():
        records = run_episode(s, e, utts, args, output_root, per_utterance_dir, work_dir)
        for rec in records:
            save_record(rec, per_utterance_dir, summary_jsonl_path)
        all_records.extend(records)
    run_total = time.time() - run_t0

    # --- 요약 csv 저장 ---
    with open(summary_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "uid", "turn_uid", "season", "episode", "source_text", "turn_text_en", "final_translation", "turn_text_ko",
            "dub_text", "align_status", "turn_time_source", "start_ms", "end_ms", "csv_start_ms",
            "speaker_id", "spk_cluster_sim", "suspect_multi_speaker", "final_pass", "retry_count", "turn_split_method",
            "voice", "ref_kind", "ref_id", "ref_dur", "ref_prosody_dist", "ref_emotion_mismatch", "emotion",
            "clone_spk_sim", "target_dur", "final_dur", "dur_ratio", "tempo", "rewrites", "dub_status",
            "t_total", "t_dubbing",
        ])
        for r in all_records:
            ra = r["alignment"] or {}
            for t in r.get("turns") or [{}]:
                a = t.get("alignment") or {}
                d = t.get("dubbing") or {}
                ref = d.get("ref") or {}
                emo = ((t.get("dubbing_plan") or {}).get("emotion") or {})
                writer.writerow([
                    r["uid"], t.get("tuid", ""), r["season"], r["episode"], r["source_text"], t.get("text_en", ""),
                    r["final_translation"], t.get("text_ko", ""), d.get("dub_text", ""),
                    ra.get("status"), a.get("time_source"), a.get("start_ms"), a.get("end_ms"), ra.get("csv_start_ms"),
                    a.get("speaker_id"), a.get("spk_sim"), a.get("suspect_multi_speaker"),
                    r["final_pass"], r["retry_count"], r.get("turn_split_method"),
                    d.get("voice", ""), ref.get("kind", ""), ref.get("ref_id", ""), ref.get("ref_dur", ""),
                    ref.get("prosody_dist", ""), ref.get("emotion_mismatch", ""),
                    f"{emo.get('primary', '')}:{emo.get('intensity', '')}" if emo else "",
                    d.get("spk_sim", ""), d.get("target_dur", ""), d.get("final_dur", ""), d.get("dur_ratio", ""),
                    d.get("tempo", ""), len(d.get("rewrites", [])), d.get("status", ""),
                    r["timing"].get("total", ""), (d.get("seconds") or ""),
                ])

    # --- 실행 메타/통계 저장 ---
    def _avg(lst):
        return round(statistics.mean(lst), 4) if lst else None

    stage_keys = ["media_extraction", "turn_split", "dubbing_planner", "total", "dubbing"]
    all_turns = [t for r in all_records for t in r.get("turns", [])]
    dubbed = [t["dubbing"] for t in all_turns if (t.get("dubbing") or {}).get("wav_path")]
    meta = {
        "run_id": run_id,
        "args": vars(args),
        "voice_mode": config.VOICE_MODE,
        "tts_model": config.TTS_MODEL_ID,
        "num_utterances": len(all_records),
        "num_turns": len(all_turns),
        "num_multi_turn_rows": sum(1 for r in all_records if len(r.get("turns", [])) > 1),
        "turn_split_methods": dict(Counter(r.get("turn_split_method") for r in all_records
                                           if len(r.get("turns", [])) > 1)),
        "align_status": dict(Counter((r["alignment"] or {}).get("status") for r in all_records)),
        "dub_status": dict(Counter((t.get("dubbing") or {}).get("status") for t in all_turns)),
        "num_speakers_used": len({(t.get("alignment") or {}).get("speaker_id") for t in all_turns
                                  if (t.get("dubbing") or {}).get("wav_path")}),
        "ref_kinds": dict(Counter(((d.get("ref") or {}).get("kind")) for d in dubbed)),
        "mean_clone_spk_sim": _avg([d["spk_sim"] for d in dubbed if d.get("spk_sim") is not None]),
        "pass_rate": round(sum(1 for r in all_records if r.get("final_pass")) / len(all_records), 4) if all_records else None,
        "error_count": sum(1 for r in all_records if r.get("error")),
        "total_retries": sum(r.get("retry_count", 0) for r in all_records),
        "total_length_rewrites": sum(len(d.get("rewrites", [])) for d in dubbed),
        "mean_abs_dur_error": _avg([abs(d["dur_ratio"] - 1) for d in dubbed if d.get("dur_ratio") is not None]),
        "run_total_seconds": round(run_total, 2),
        "avg_seconds_per_stage": {k: _avg([r["timing"][k] for r in all_records if r["timing"].get(k)]) for k in stage_keys},
        "avg_seconds_per_turn_dubbing": _avg([d["seconds"] for d in dubbed if d.get("seconds")]),
        "outputs": {f"s{r['season']:02d}e{r['episode']:02d}": r.get("mix") for r in all_records},
    }
    with open(run_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== 실행 요약 ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n[run] per-utterance JSON: {per_utterance_dir}")
    print(f"[run] summary jsonl     : {summary_jsonl_path}")
    print(f"[run] summary csv       : {summary_csv_path}")
    print(f"[run] run meta          : {run_meta_path}")


if __name__ == "__main__":
    main()
