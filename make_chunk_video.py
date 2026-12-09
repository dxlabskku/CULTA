"""
청크별 더빙 영상 만들기 (돌고 있는 실행과 별개로, 끝난 청크만 골라서). GPU 안 씀.

run_srt.py --chunk-size 로 돌린 출력 폴더에서, 더빙(TTS)까지 끝난 청크마다
그 청크 구간만 잘라 더빙 영상을 만든다:  <output-dir>/chunk_XXX/dubbed.mp4, dubbed_sub.mp4, dubbed_<언어>.srt

  python make_chunk_video.py outputs/parasite_1_en2ko_c100            # 끝난 청크 전부
  python make_chunk_video.py outputs/parasite_1_en2ko_c100 --chunks 0 # 0번 청크만
  python make_chunk_video.py outputs/parasite_1_en2ko_c100 --overwrite

영상은 <output-dir>/input_clip.mp4 (--start/--end 로 잘라 둔 것). 자르지 않고 돌렸으면 --video 로 원본 영상을 준다.
"""
import argparse
import glob
import json
import os
import sys

import content

content.setup_from_argv()  # --source-lang / --target-lang 를 config import 전에 읽는다

import audio_utils  # noqa: E402
import config  # noqa: E402
import languages  # noqa: E402
import mixer  # noqa: E402


def chunk_items(ep_dir):
    items, ep = [], None
    for p in sorted(glob.glob(os.path.join(ep_dir, config.PER_UTTERANCE_DIR_NAME, "*.json"))):
        r = json.load(open(p, encoding="utf-8"))
        ep = ep or (r["season"], r["episode"])
        for t in r.get("turns", []):
            d = t.get("dubbing") or {}
            if d.get("wav_path") and os.path.exists(d["wav_path"]):
                items.append({"uid": t["tuid"], "start_ms": d["start_ms"], "end_ms": t["alignment"]["end_ms"],
                              "wav_path": d["wav_path"], "final_dur": d["final_dur"], "dub_text": d["dub_text"]})
    return items, ep


def main():
    p = argparse.ArgumentParser(description="청크별 더빙 영상 만들기")
    languages.add_args(p)
    p.add_argument("output_dir", help="run_srt.py 의 --output-dir")
    p.add_argument("--chunks", default=None, help="청크 번호 (예: 0,2-3). 기본: 더빙이 끝난 청크 전부")
    p.add_argument("--video", default=None, help="영상 (기본: <output-dir>/input_clip.mp4)")
    p.add_argument("--overwrite", action="store_true", help="이미 만든 청크 영상도 다시 만든다")
    a = p.parse_args()

    out_root = os.path.abspath(a.output_dir)
    video = os.path.abspath(a.video) if a.video else os.path.join(out_root, "input_clip.mp4")
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 저장된 wav 경로가 이 폴더 기준 상대경로라서
    if not os.path.exists(video):
        sys.exit(f"영상이 없습니다: {video}  (--video 로 지정)")
    want = None
    if a.chunks:
        want = set()
        for part in a.chunks.split(","):
            x, _, y = part.partition("-")
            want.update(range(int(x), int(y or x) + 1))

    tgt = languages.TARGET.code
    for ep_dir in sorted(glob.glob(os.path.join(out_root, "chunk_*"))):
        k = int(os.path.basename(ep_dir).split("_")[1])
        if want is not None and k not in want:
            continue
        done = os.path.join(ep_dir, "done.json")
        if not os.path.exists(done) or json.load(open(done)).get("stages") != "all":
            print(f"[chunk_{k:03d}] 아직 더빙이 안 끝남, 건너뜀")
            continue
        if os.path.exists(os.path.join(ep_dir, "dubbed_sub.mp4")) and not a.overwrite:
            print(f"[chunk_{k:03d}] 이미 있음: {ep_dir}/dubbed_sub.mp4")
            continue
        items, ep = chunk_items(ep_dir)
        if not items:
            print(f"[chunk_{k:03d}] 더빙된 턴 없음")
            continue
        vocals, bg = audio_utils.separate_episode(video, *ep)  # 캐시된 소스 분리 결과
        start = max(min(it["start_ms"] for it in items) / 1000 - config.CLIP_PAD_SEC, 0.0)
        end = max(max(it["end_ms"] / 1000, it["start_ms"] / 1000 + it["final_dur"]) for it in items) + config.CLIP_PAD_SEC
        out = mixer.mix(items, vocals, bg, video, ep_dir, start, end)
        srt = os.path.join(ep_dir, f"dubbed_{tgt}.srt")
        mixer.write_srt(items, srt, start)
        sub = mixer.burn_subtitles(out["video"], srt, os.path.join(ep_dir, "dubbed_sub.mp4"))
        print(f"[chunk_{k:03d}] {start:.1f}~{end:.1f}s, 더빙 턴 {len(items)}개 -> {out['video']} / {sub}")


if __name__ == "__main__":
    main()
