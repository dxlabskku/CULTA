"""
원문 SRT 자막 + 영상 실행: 번역 + 더빙 (원문/번역 언어는 config.SOURCE_LANG / TARGET_LANG).
언어 방향: --source-lang / --target-lang (기본 en -> ko). 예: 한국어 영화를 영어로: --source-lang ko --target-lang en

데이터는 옵션으로, 작품은 --content(json) 또는 --title/--genre 로 넣는다 (코드에 경로 없음).
  # 기생충: 영화 전체 영상 + 전체 자막에서 3235~3296초만 잘라서
  python run_srt.py --content contents/parasite.json \
      --video 기생충.mkv --subtitle 기생충.ko.srt --start 3235 --end 3296 --ref-subtitle 기생충.eng.srt
  # 이미 잘라 둔 클립이면: 클립이 자막 시간의 몇 초부터인지만 알려준다
  python run_srt.py --content contents/parasite.json \
      --video parasite_clip.mp4 --subtitle 기생충.ko.srt --subtitle-offset 3235 --duration 61
  # 폴더 지정: 폴더 안의 *.ko.srt(원문) / *.eng.srt(비교) 를 쓰고, 자막 시간 범위만큼 영화에서 잘라 처리
  python run_srt.py --content contents/parasite.json --input-dir ../1 --video 기생충.mkv
  # json 없이
  python run_srt.py --title "Parasite" --genre film --year 2019 --video ... --subtitle ...

옵션: --voice-mode clone|preset (기본: 작품 json 값, 없으면 preset), --stages ab (번역/계획까지만)
      --chunk-size 50 : 발화 50개씩 끊어서 처리 (중간 결과는 chunk_000/ ...), 끝나면 결과를 한 파일로 합친다
                        -> <output-dir>/dubbed.mp4, dubbed_sub.mp4, dubbed_<언어>.srt, compare.md, compare.json
      --chunks 0,3-5  : 그중 일부 청크만. 같은 --output-dir 로 다시 돌리면 끝난 청크는 건너뛴다(이어하기)
culture_news 라벨(json) 입력은 run_culture.py 를 쓴다.
"""
import argparse
import os
import subprocess
import sys

import content

content.setup_from_argv()  # 작품 옵션을 먼저 읽는다 (config/에이전트 import 전에)

import config  # noqa: E402
import languages  # noqa: E402

SRC, TGT = languages.SOURCE.code, languages.TARGET.code
_SUFFIX = {SRC: list(languages.SOURCE.suffixes), TGT: list(languages.TARGET.suffixes)}


def parse_args():
    p = argparse.ArgumentParser(description=f"{config.SOURCE_LANG} SRT + 영상 -> {config.TARGET_LANG} 번역 + 더빙")
    content.add_args(p)
    g = p.add_argument_group("데이터")
    g.add_argument("--input-dir", default=None,
                   help=f"입력 폴더: {_SUFFIX[SRC]}(원문), {_SUFFIX[TGT]}(비교), 영상(있으면). 자막 시간 범위만큼 자동으로 자른다")
    g.add_argument("--video", default=None, help="영상 파일 (영화 전체도 가능)")
    g.add_argument("--subtitle", default=None, help="원문 SRT 자막. 줄 앞 '(이름)' / 'NAME:'은 화자 라벨로 쓴다")
    g.add_argument("--start", type=float, default=None, help="이 시점(초)부터 잘라서 처리 (영상과 자막 모두)")
    g.add_argument("--end", type=float, default=None, help="이 시점(초)까지 잘라서 처리")
    g.add_argument("--subtitle-offset", type=float, default=0.0,
                   help="영상이 이미 잘린 클립일 때, 클립 시작이 자막 시간의 몇 초인지")
    g.add_argument("--duration", type=float, default=None, help="--subtitle-offset 과 함께: 클립 길이(초)")
    g.add_argument("--ref-subtitle", default=None, help="비교용 자막 SRT (예: 원래 번역 자막). compare.md 에 같이 나온다")
    p.add_argument("--stages", choices=["ab", "all"], default="all", help="ab: 번역/계획까지만")
    p.add_argument("--chunk-size", type=int, default=0, help="발화 N개씩 끊어서 처리 (0: 한 번에)")
    p.add_argument("--chunks", default=None, help="처리할 청크 번호 (예: 0,3-5). 기본: 전부")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--keep-media", action="store_true")
    return p.parse_args()


def resolve_input_dir(a, src_suffixes, ref_suffixes):
    """--input-dir: 폴더 안의 원문 자막/비교 자막/영상을 찾고, --start/--end 가 없으면 원문 자막 시간 범위로 정한다."""
    import glob
    import re as _re
    if not a.input_dir:
        if not a.subtitle or not a.video:
            sys.exit("--input-dir 또는 (--video 와 --subtitle) 을 지정하세요.")
        return a
    files = sorted(glob.glob(os.path.join(a.input_dir, "*")))
    pick = lambda sufs: next((f for f in files for s in sufs if f.lower().endswith(s)), None)
    a.subtitle = a.subtitle or pick(src_suffixes)
    a.ref_subtitle = a.ref_subtitle or pick(ref_suffixes)
    a.video = a.video or pick([".mp4", ".mkv", ".mov", ".avi", ".m4v"])
    if not a.subtitle:
        sys.exit(f"{a.input_dir} 에서 원문 자막({'/'.join(src_suffixes)})을 찾지 못했습니다.")
    if not a.video:
        sys.exit(f"{a.input_dir} 에 영상이 없습니다. --video 로 영상(영화 전체도 가능)을 지정하세요.")
    if a.start is None and a.end is None and getattr(a, "subtitle_offset", 0.0) == 0.0:
        ts = _re.findall(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
                         open(a.subtitle, encoding="utf-8-sig").read())
        sec = lambda h, m, s_, ms: int(h) * 3600 + int(m) * 60 + int(s_) + int(ms) / 1000
        a.start = max(min(sec(*t[:4]) for t in ts) - 1.0, 0.0)
        a.end = max(sec(*t[4:]) for t in ts) + 1.0
        print(f"[input-dir] 자막 시간 범위로 영상 자르기: {a.start:.1f}s ~ {a.end:.1f}s")
    return a


ARGS = resolve_input_dir(parse_args(), _SUFFIX[SRC], _SUFFIX[TGT])

import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import audio_utils  # noqa: E402
import mixer  # noqa: E402
import models  # noqa: E402
import srt_loader as L  # noqa: E402
import run_culture  # noqa: E402
from tts_client import TTSClient  # noqa: E402


def cut_clip(video, start, end, out_path):
    """영상 [start, end] 구간을 잘라 mp4로 (재인코딩, 프레임 정확)."""
    if not os.path.exists(out_path):
        cmd = [config.FFMPEG_BIN, "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", video]
        if end is not None:
            cmd += ["-t", f"{end - start:.3f}"]
        cmd += ["-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k", out_path]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            sys.exit(f"영상 자르기 실패: {proc.stderr.decode(errors='ignore')[-1000:]}")
    return out_path


def write_comparison(st, ref_cues, out_dir):
    rows = []
    for rec in st["records"]:
        turns = rec.get("turns") or [{}]
        a0, a1 = turns[0].get("alignment") or {}, turns[-1].get("alignment") or {}
        s, e = (a0.get("start_ms") or 0) / 1000, (a1.get("end_ms") or 0) / 1000
        refs = [c for c in ref_cues if s - 0.4 <= (c["start"] + c["end"]) / 2 <= e + 0.4]
        rows.append({"uid": rec["uid"], "start": round(s, 2), "end": round(e, 2),
                     "speaker": "/".join(str((t.get("alignment") or {}).get("speaker_label")) for t in turns),
                     "source_subtitle": rec["source_text"], "ours_translation": rec["final_translation"],
                     "ours_dub_text": " ".join((t.get("dubbing") or {}).get("dub_text", "") for t in turns).strip(),
                     "voice": "/".join(str((t.get("dubbing") or {}).get("voice", "")) for t in turns),
                     "ref_subtitle": " ".join(c["text"] for c in refs), "pass": rec["final_pass"]})
    json.dump(rows, open(os.path.join(out_dir, "compare.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "compare.md"), "w", encoding="utf-8") as f:
        f.write("| # | time | 화자 | 원문 자막 | 우리 번역 | 비교 자막 |\n|---|---|---|---|---|---|\n")
        for i, r in enumerate(rows):
            f.write(f"| {i} | {r['start']}-{r['end']} | {r['speaker']} | {r['source_subtitle']} | {r['ours_translation']} | {r['ref_subtitle']} |\n")


def main():
    a = ARGS
    out_root = a.output_dir or os.path.join(config.OUTPUT_ROOT, time.strftime(f"{content.NAME}{'_' + os.path.basename(os.path.normpath(a.input_dir)) if a.input_dir else ''}_{SRC}2{TGT}_%Y%m%d_%H%M%S"))
    work_dir = os.path.join(out_root, "_media_tmp")
    os.makedirs(work_dir, exist_ok=True)

    video, offset, duration = os.path.abspath(a.video), a.subtitle_offset, a.duration
    if a.start is not None or a.end is not None:
        start = a.start or 0.0
        video = cut_clip(video, start, a.end, os.path.join(out_root, "input_clip.mp4"))
        offset, duration = a.subtitle_offset + start, (a.end - start) if a.end is not None else None
    print(f"[{SRC}2{TGT}] content={content.NAME} ({content.P['work']}) voice_mode={config.VOICE_MODE} "
          f"tts={config.TTS_MODEL_ID}\n[{SRC}2{TGT}] video={video} subtitle={a.subtitle} offset={offset}s duration={duration}")

    t0 = time.time()
    utts_all, align_all, _ = L.load_clip(video, a.subtitle, offset, duration)
    ref = L.load_ref_cues(a.ref_subtitle, offset, duration) if a.ref_subtitle else []
    n = a.chunk_size if a.chunk_size and a.chunk_size > 0 else len(utts_all)
    chunks = [utts_all[i:i + n] for i in range(0, len(utts_all), n)]
    chunked = len(chunks) > 1
    selected = parse_chunks(a.chunks, len(chunks))
    print(f"[{SRC}2{TGT}] 발화 {len(utts_all)}개 -> 청크 {len(chunks)}개 (청크당 {n}개), 처리할 청크 {selected}")

    prev_tr = {}  # 청크를 넘어가도 앞 번역을 문맥으로 이어 쓴다
    for k, chunk in enumerate(chunks):
        name = f"chunk_{k:03d}" if chunked else content.NAME.upper()
        ep_dir = os.path.join(out_root, name)
        done = os.path.join(ep_dir, "done.json")
        if k not in selected or os.path.exists(done):
            for p in glob.glob(os.path.join(ep_dir, config.PER_UTTERANCE_DIR_NAME, "*.json")):  # 끝난 청크 번역 -> 문맥
                r = json.load(open(p, encoding="utf-8"))
                if r.get("final_translation") and not r.get("error"):
                    prev_tr[r["uid"]] = r["final_translation"]
            if k in selected:
                print(f"[{name}] 이미 끝남, 건너뜀")
            continue
        t1 = time.time()
        st = run_culture.stage_ab(content.NAME.upper(), work_dir, out_root, a.keep_media,
                                  loader=lambda c=chunk: (c, {u.uid: align_all[u.uid] for u in c}, {}),
                                  prev_tr=prev_tr, ep_name=name)
        print(f"[{name}] A+B 완료 ({time.time() - t1:.0f}s)")
        write_comparison(st, ref, ep_dir)
        if a.stages == "all":
            models.unload_omni()
            tts = TTSClient(os.path.join(out_root, "tts_worker.log"))
            try:
                run_culture.stage_cd(st, tts, mix=not chunked)  # 청크면 합성은 마지막에 한 번
            finally:
                tts.close()
            write_comparison(st, ref, ep_dir)
        json.dump({"chunk": k, "utterances": [u.uid for u in chunk], "seconds": round(time.time() - t1, 1),
                   "stages": a.stages}, open(done, "w"), indent=1)
        print(f"[{name}] 완료 ({time.time() - t1:.0f}s): {ep_dir}")
    if chunked:
        merge_chunks(out_root, chunks, utts_all, video, ref, a.stages == "all")
    print(f"[{SRC}2{TGT}] 전체 완료 ({time.time() - t0:.0f}s): {out_root}")


def merge_chunks(out_root, chunks, utts_all, video, ref, do_mix):
    """끝난 청크들의 결과를 한 파일로: 전체 구간 더빙 영상 + 자막 + 비교표."""
    records, missing = [], []
    for k, chunk in enumerate(chunks):
        ep_dir = os.path.join(out_root, f"chunk_{k:03d}")
        if not os.path.exists(os.path.join(ep_dir, "done.json")):
            missing.append(k)
            continue
        for u in chunk:
            p = os.path.join(ep_dir, config.PER_UTTERANCE_DIR_NAME, f"{u.uid}.json")
            if os.path.exists(p):
                records.append(json.load(open(p, encoding="utf-8")))
    write_comparison({"records": records}, ref, out_root)
    print(f"[merge] 비교표: {os.path.join(out_root, 'compare.md')} (발화 {len(records)}개"
          + (f", 아직 안 끝난 청크 {missing})" if missing else ")"))
    if not do_mix:
        return
    items = []
    for rec in records:
        for turn in rec.get("turns", []):
            d = turn.get("dubbing") or {}
            if d.get("wav_path") and os.path.exists(d["wav_path"]):
                items.append({"uid": turn["tuid"], "start_ms": d["start_ms"], "end_ms": turn["alignment"]["end_ms"],
                              "wav_path": d["wav_path"], "final_dur": d["final_dur"], "dub_text": d["dub_text"]})
    if not items:
        return
    s, e = utts_all[0].season, utts_all[0].episode
    vocals, bg = audio_utils.separate_episode(video, s, e)  # 캐시된 소스 분리 결과
    mix_out = mixer.mix(items, vocals, bg, video, out_root, 0.0, None)
    srt = os.path.join(out_root, f"dubbed_{TGT}.srt")
    mixer.write_srt(items, srt, 0.0)
    mix_out["video_sub"] = mixer.burn_subtitles(mix_out["video"], srt, os.path.join(out_root, "dubbed_sub.mp4"))
    print(f"[merge] 합친 더빙 영상: {mix_out['video']} (자막본: {mix_out['video_sub']}), 더빙 턴 {len(items)}개"
          + (f" / 아직 안 끝난 청크 {missing} 는 원본 음성" if missing else ""))


def parse_chunks(spec, total):
    if not spec:
        return list(range(total))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            x, y = part.split("-")
            out.update(range(int(x), int(y) + 1))
        elif part:
            out.add(int(part))
    return sorted(k for k in out if 0 <= k < total)


if __name__ == "__main__":
    main()
