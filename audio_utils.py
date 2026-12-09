"""
오디오 유틸리티.

- 에피소드 전체 오디오 추출 + demucs 소스 분리 (vocals / no_vocals) -> 에피소드 캐시
- 구간 잘라내기, 리샘플
- 원본 발화 운율 측정 (librosa: pitch, energy, 말속도) -> Dubbing Planner 입력
- 생성 음성 후처리: 앞뒤 무음 제거, 속도 보정(ffmpeg atempo), RMS 맞추기

torchaudio.load는 torchcodec 의존성 문제로 이 환경에서 동작하지 않으므로
파일 입출력은 soundfile/ffmpeg만 사용한다.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

import config
import languages


def _run(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{proc.stderr.decode(errors='ignore')[-2000:]}")
    return proc


def episode_cache_dir(season: int, episode: int) -> str:
    d = os.path.join(config.CACHE_ROOT, f"s{season:02d}e{episode:02d}")
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 에피소드 오디오 + 소스 분리
# ---------------------------------------------------------------------------
def extract_episode_audio(video_path: str, out_path: str, sr: int = None) -> str:
    sr = sr or config.MIX_SAMPLE_RATE
    if not os.path.exists(out_path):
        _run([config.FFMPEG_BIN, "-y", "-v", "error", "-i", video_path, "-vn", "-ac", "2", "-ar", str(sr), out_path])
    return out_path


def separate_episode(video_path: str, season: int, episode: int) -> Tuple[str, str]:
    """에피소드 오디오를 vocals / no_vocals 로 분리해서 캐시. (vocals_path, no_vocals_path) 반환."""
    cdir = episode_cache_dir(season, episode)
    vocals_path = os.path.join(cdir, "vocals.wav")
    bg_path = os.path.join(cdir, "no_vocals.wav")
    if os.path.exists(vocals_path) and os.path.exists(bg_path):
        return vocals_path, bg_path

    mix_path = extract_episode_audio(video_path, os.path.join(cdir, "mix.wav"))

    import torch
    from demucs.api import Separator

    separator = Separator(model=config.DEMUCS_MODEL, device="cuda", progress=False)
    wav, sr = sf.read(mix_path, dtype="float32", always_2d=True)  # (T, C)
    wav_t = torch.from_numpy(wav.T.copy())
    if sr != separator.samplerate:
        raise ValueError(f"demucs samplerate {separator.samplerate} != {sr}")
    _, stems = separator.separate_tensor(wav_t, sr)
    vocals = stems["vocals"].cpu().numpy().T
    bg = sum(v for k, v in stems.items() if k != "vocals").cpu().numpy().T
    sf.write(vocals_path, vocals, sr)
    sf.write(bg_path, bg, sr)

    del separator, stems, wav_t
    torch.cuda.empty_cache()
    return vocals_path, bg_path


# ---------------------------------------------------------------------------
# 구간 / 리샘플
# ---------------------------------------------------------------------------
def load_mono(path: str, sr: int) -> np.ndarray:
    y, file_sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y


def slice_to_file(src_path: str, start_ms: int, end_ms: int, out_path: str, sr: int = 16000) -> str:
    """긴 wav에서 [start_ms, end_ms] 구간을 잘라 mono/sr로 저장."""
    info = sf.info(src_path)
    a = max(int(start_ms / 1000 * info.samplerate), 0)
    b = min(int(end_ms / 1000 * info.samplerate), info.frames)
    y, file_sr = sf.read(src_path, start=a, stop=max(b, a + 1), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sf.write(out_path, y, sr)
    return out_path


# ---------------------------------------------------------------------------
# 원본 발화 운율 측정 (Dubbing Planner에 수치로 전달)
# ---------------------------------------------------------------------------
def measure_prosody(vocals_clip_path: str, text: str, speech_dur_sec: float) -> dict:
    y, sr = sf.read(vocals_clip_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    out = {"speech_duration_sec": round(speech_dur_sec, 2)}
    syl = languages.count_units(text, languages.SOURCE)  # 원문 언어 기준 발화 단위(음절 등)
    out["syllables_per_sec"] = round(syl / speech_dur_sec, 2) if speech_dur_sec > 0 else None

    rms = librosa.feature.rms(y=y)[0]
    voiced_rms = rms[rms > max(rms.max() * 0.1, 1e-4)] if rms.size else rms
    out["rms_db"] = round(float(20 * np.log10(np.mean(voiced_rms) + 1e-8)), 1) if voiced_rms.size else None

    try:
        f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=600, sr=sr)
        f0 = f0[voiced & ~np.isnan(f0)] if f0 is not None else np.array([])
    except Exception:
        f0 = np.array([])
    if f0.size >= 5:
        out["pitch_median_hz"] = round(float(np.median(f0)), 1)
        lo, hi = np.percentile(f0, [10, 90])
        out["pitch_range_semitones"] = round(float(12 * np.log2(hi / lo)), 1)
    else:
        out["pitch_median_hz"] = None
        out["pitch_range_semitones"] = None
    return out


# ---------------------------------------------------------------------------
# 생성 음성 후처리
# ---------------------------------------------------------------------------
def trim_silence(y: np.ndarray, sr: int, top_db: float = 35.0, pad_sec: float = 0.03) -> np.ndarray:
    if y.size == 0:
        return y
    _, (a, b) = librosa.effects.trim(y, top_db=top_db)
    pad = int(pad_sec * sr)
    return y[max(a - pad, 0): min(b + pad, len(y))]


def change_tempo(in_path: str, out_path: str, tempo: float) -> str:
    """ffmpeg atempo로 피치를 유지한 채 속도 변경 (tempo>1 이면 빨라짐)."""
    if abs(tempo - 1.0) < 1e-3:
        if in_path != out_path:
            y, sr = sf.read(in_path, dtype="float32")
            sf.write(out_path, y, sr)
        return out_path
    _run([config.FFMPEG_BIN, "-y", "-v", "error", "-i", in_path, "-filter:a", f"atempo={tempo:.4f}", out_path])
    return out_path


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y)) + 1e-12)) if y.size else 0.0


def duration_sec(path: str) -> float:
    info = sf.info(path)
    return info.frames / info.samplerate


def count_units(text: str) -> int:
    """번역 언어 기준 발화 길이 단위 수 (한국어: 한글 음절 등. languages.count_units)."""
    return languages.count_units(text, languages.TARGET)


def estimate_duration(text: str) -> float:
    """번역문을 TTS 로 읽을 때 걸릴 시간(초) 추정."""
    return languages.estimate_duration(text, languages.TARGET)


def ensure_dir(path: Optional[str]):
    if path:
        os.makedirs(path, exist_ok=True)
