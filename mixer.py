"""
최종 합성: 배경음(no_vocals: 음악/웃음소리/효과음) + 원본 보컬(더빙한 구간만 제거) + 번역 언어 더빙.

- 더빙한 대사의 원본 발화 구간만 원본 보컬을 지운다 (짧은 fade). 더빙하지 않은 소리
  (영상에만 있는 감탄사, CSV에 없는 대사 등)는 원본 그대로 남는다.
- 더빙 음성은 같은 구간 원본 보컬의 RMS에 맞춘다.
- 구간 실행이면 해당 구간만 잘라 mp4(재인코딩)로, 전체면 영상 스트림을 그대로 복사한다.
"""

from __future__ import annotations

import os
from typing import List, Optional

import librosa
import numpy as np
import soundfile as sf

import audio_utils
import config


def _read_range(path: str, start_s: float, end_s: Optional[float], sr: int) -> np.ndarray:
    info = sf.info(path)
    a = int(start_s * info.samplerate)
    b = info.frames if end_s is None else min(int(end_s * info.samplerate), info.frames)
    y, file_sr = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    if file_sr != sr:
        y = librosa.resample(y.T, orig_sr=file_sr, target_sr=sr).T
    return y


def mix(
    items: List[dict],
    vocals_path: str,
    bg_path: str,
    video_path: str,
    out_dir: str,
    clip_start_s: float = 0.0,
    clip_end_s: Optional[float] = None,
) -> dict:
    """
    items: [{"start_ms", "end_ms"(원본 발화 끝), "wav_path"(길이 보정된 더빙)}]
    clip_end_s=None 이면 에피소드 끝까지.
    """
    sr = config.MIX_SAMPLE_RATE
    vocals = _read_range(vocals_path, clip_start_s, clip_end_s, sr)
    bg = _read_range(bg_path, clip_start_s, clip_end_s, sr)
    n = min(len(vocals), len(bg))
    vocals, bg = vocals[:n], bg[:n]

    mask = np.ones(n, dtype=np.float32)
    dub = np.zeros((n, 2), dtype=np.float32)
    fade = max(int(config.CROSSFADE_SEC * sr), 1)

    for it in items:
        s = int((it["start_ms"] / 1000 - clip_start_s) * sr)
        e = int((it["end_ms"] / 1000 - clip_start_s) * sr)
        y, ysr = sf.read(it["wav_path"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if ysr != sr:
            y = librosa.resample(y, orig_sr=ysr, target_sr=sr)

        # 원본 보컬 제거 구간: 원본 발화 구간과 더빙 길이 중 긴 쪽
        ms, me = max(s - fade, 0), min(max(e, s + len(y)) + fade, n)
        if me <= ms:
            continue
        orig_rms = audio_utils.rms(vocals[ms:me].mean(axis=1))
        mask[ms:me] = 0.0
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if ms - fade >= 0:
            mask[ms - fade:ms] = np.minimum(mask[ms - fade:ms], ramp[::-1])
        if me + fade <= n:
            mask[me:me + fade] = np.minimum(mask[me:me + fade], ramp)

        # 더빙 음량을 원본 보컬 RMS에 맞춤 (±12dB 제한)
        gain = orig_rms / max(audio_utils.rms(y), 1e-6)
        gain = float(np.clip(gain, 10 ** (-12 / 20), 10 ** (12 / 20)))
        seg = y * gain
        a, b = max(s, 0), min(s + len(seg), n)
        if b > a:
            dub[a:b] += seg[a - s:b - s, None]

    out = bg + vocals * mask[:, None] + dub
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out *= 0.99 / peak

    os.makedirs(out_dir, exist_ok=True)
    audio_path = os.path.join(out_dir, "dubbed_audio.wav")
    sf.write(audio_path, out, sr)

    video_out = os.path.join(out_dir, "dubbed.mp4")
    dur = n / sr
    if clip_start_s > 0 or clip_end_s is not None:
        audio_utils._run([
            config.FFMPEG_BIN, "-y", "-v", "error",
            "-ss", f"{clip_start_s:.3f}", "-t", f"{dur:.3f}", "-i", video_path,
            "-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", video_out,
        ])
        # 비교용 원본 구간
        orig_out = os.path.join(out_dir, "original_clip.mp4")
        audio_utils._run([
            config.FFMPEG_BIN, "-y", "-v", "error",
            "-ss", f"{clip_start_s:.3f}", "-t", f"{dur:.3f}", "-i", video_path,
            "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", orig_out,
        ])
    else:
        orig_out = None
        audio_utils._run([
            config.FFMPEG_BIN, "-y", "-v", "error", "-i", video_path, "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", video_out,
        ])
    return {"audio": audio_path, "video": video_out, "original_clip": orig_out,
            "clip_start_s": round(clip_start_s, 3), "clip_dur_s": round(dur, 3)}


def burn_subtitles(video_path: str, srt_path: str, out_path: str) -> str:
    """srt를 영상 하단에 burn-in (영상 재인코딩, 오디오는 복사)."""
    vf = (f"subtitles=filename={srt_path}:charenc=UTF-8:fontsdir={config.SUB_FONTS_DIR}"
          f":force_style='FontName={config.SUB_FONT_NAME},{config.SUB_STYLE}'")
    audio_utils._run([
        config.FFMPEG_BIN, "-y", "-v", "error", "-i", video_path, "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "copy", out_path,
    ])
    return out_path


def write_srt(items: List[dict], path: str, clip_start_s: float = 0.0):
    """더빙 대본 자막 (영상/클립 기준 시간)."""
    def fmt(ms):
        ms = max(int(ms), 0)
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    with open(path, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            s = it["start_ms"] - clip_start_s * 1000
            e = s + it["final_dur"] * 1000
            f.write(f"{i}\n{fmt(s)} --> {fmt(e)}\n{it['dub_text']}\n\n")
