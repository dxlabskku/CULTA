"""
영상에서 발화 구간(eng_start_ms ~ eng_end_ms)에 해당하는
- 프레임 N장 (등간격 캡처)
- 오디오 세그먼트(wav)
를 추출하는 유틸리티. 전부 ffmpeg 서브프로세스로 처리합니다 (system ffmpeg 필요).

.smi 자막 폴더에는 자막만 있고 실제 영상 파일명은 조금씩 다를 수 있어서,
"{season}x{episode:02d}" 패턴(예: 1x01)을 파일명에서 찾아 자동 매칭합니다.
"""

from __future__ import annotations

import glob
import os
import subprocess
from dataclasses import dataclass
from typing import List, Optional

import config


class VideoNotFoundError(FileNotFoundError):
    pass


@dataclass
class UtteranceMedia:
    frame_paths: List[str]
    audio_path: Optional[str]
    video_path: str


def find_video_file(season: int, episode: int) -> str:
    if episode in getattr(config, "CLIP_VIDEO_OVERRIDE", {}):
        return config.CLIP_VIDEO_OVERRIDE[episode]
    # ko2en: culture_news 클립은 episode 번호 = KNE 번호 (KNE_09372.mp4)
    clip = os.path.join(getattr(config, "CULTURE_VIDEO_DIR", ""), f"KNE_{episode:05d}.mp4")
    if os.path.exists(clip):
        return clip
    video_dir = config.video_dir_for_season(season)
    if not os.path.isdir(video_dir):
        raise VideoNotFoundError(f"시즌 영상 폴더가 없습니다: {video_dir}")

    pattern_variants = [
        f"{season}x{episode:02d}",   # 1x01
        f"{season:02d}x{episode:02d}",  # 01x01
        f"S{season:02d}E{episode:02d}",  # S01E01
    ]

    candidates = []
    for ext in config.VIDEO_EXTENSIONS:
        candidates.extend(glob.glob(os.path.join(video_dir, f"*{ext}")))

    for c in candidates:
        base = os.path.basename(c).lower()
        for pat in pattern_variants:
            if pat.lower() in base:
                return c

    raise VideoNotFoundError(
        f"S{season:02d}E{episode:02d} 에 해당하는 영상 파일을 {video_dir} 에서 찾지 못했습니다. "
        f"파일명 패턴을 확인해주세요 (예: Friends.{season}x{episode:02d}....mp4)."
    )


def _run_ffmpeg(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg 실행 실패\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stderr: {proc.stderr.decode(errors='ignore')[-2000:]}"
        )


def extract_frames(
    video_path: str,
    start_ms: int,
    end_ms: int,
    out_dir: str,
    uid: str,
    num_frames: int = None,
) -> List[str]:
    num_frames = num_frames or config.NUM_FRAMES_PER_UTTERANCE
    os.makedirs(out_dir, exist_ok=True)

    duration_ms = max(end_ms - start_ms, 1)
    # 등간격 타임스탬프 (구간이 아주 짧으면 같은 지점 근처에서 반복 추출됨)
    if num_frames == 1:
        timestamps_ms = [start_ms + duration_ms // 2]
    else:
        step = duration_ms / (num_frames - 1) if num_frames > 1 else 0
        timestamps_ms = [int(start_ms + step * i) for i in range(num_frames)]

    frame_paths = []
    for i, ts_ms in enumerate(timestamps_ms):
        ts_sec = max(ts_ms, 0) / 1000.0
        out_path = os.path.join(out_dir, f"{uid}_frame{i}.jpg")
        cmd = [
            config.FFMPEG_BIN, "-y",
            "-ss", f"{ts_sec:.3f}",
            "-i", video_path,
            "-frames:v", "1",
            "-q:v", "2",
            out_path,
        ]
        try:
            _run_ffmpeg(cmd)
        except RuntimeError:
            # 구간 끝이 영상 길이를 넘는 경우(라벨 끝 시각 == 영상 끝): 영상 끝에서 0.5초 전 프레임으로 대체
            cmd2 = [config.FFMPEG_BIN, "-y", "-sseof", "-0.5", "-i", video_path, "-frames:v", "1", "-q:v", "2", out_path]
            _run_ffmpeg(cmd2)
        frame_paths.append(out_path)

    return frame_paths


def extract_audio_segment(
    video_path: str,
    start_ms: int,
    end_ms: int,
    out_dir: str,
    uid: str,
    sample_rate: int = 16000,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    start_sec = max(start_ms, 0) / 1000.0
    duration_sec = max(end_ms - start_ms, 1) / 1000.0
    out_path = os.path.join(out_dir, f"{uid}_audio.wav")

    cmd = [
        config.FFMPEG_BIN, "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", video_path,
        "-t", f"{duration_sec:.3f}",
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        out_path,
    ]
    _run_ffmpeg(cmd)
    return out_path


def get_utterance_media(
    season: int,
    episode: int,
    start_ms: int,
    end_ms: int,
    uid: str,
    work_dir: str,
) -> UtteranceMedia:
    video_path = find_video_file(season, episode)
    frame_paths = extract_frames(video_path, start_ms, end_ms, os.path.join(work_dir, "frames"), uid)
    audio_path = extract_audio_segment(video_path, start_ms, end_ms, os.path.join(work_dir, "audio"), uid)
    return UtteranceMedia(frame_paths=frame_paths, audio_path=audio_path, video_path=video_path)
