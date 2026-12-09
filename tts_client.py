"""
TTS 워커(tts_worker.py)를 별도 프로세스로 띄우고 요청을 보내는 클라이언트.
"""

from __future__ import annotations

import json
import os
import subprocess
from typing import Optional

import config


class TTSClient:
    def __init__(self, log_path: str):
        worker = os.path.join(config.PROJECT_ROOT, "tts_worker.py")
        if not os.path.exists(config.TTS_PYTHON):
            raise FileNotFoundError(
                f"TTS venv가 없습니다: {config.TTS_PYTHON}\n"
                "생성: python -m venv --system-site-packages .tts_venv && "
                ".tts_venv/bin/pip install transformers==4.57.3 accelerate==1.12.0 'huggingface_hub<1.0' && "
                ".tts_venv/bin/pip install --no-deps qwen-tts==0.1.1"
            )
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._log = open(log_path, "a", encoding="utf-8")
        # -I: 프로젝트 폴더의 config.py/models.py 등이 워커의 import를 가리지 않도록 격리
        self.proc = subprocess.Popen(
            [config.TTS_PYTHON, "-I", "-u", worker, config.TTS_MODEL_ID],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, encoding="utf-8", bufsize=1,
        )
        ready = self._read()
        self.speakers = ready.get("speakers") or []

    def _read(self) -> dict:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"TTS 워커가 종료되었습니다. 로그: {self._log.name}")
            if line.startswith("@@JSON "):
                return json.loads(line[len("@@JSON "):])
            self._log.write(line)

    def synthesize(self, text: str, out_path: str, speaker: Optional[str] = None, instruct: Optional[str] = None,
                   ref: Optional[dict] = None, seed: Optional[int] = None,
                   max_new_tokens: Optional[int] = None) -> dict:
        """preset 모드: speaker(+instruct). clone 모드: ref={"path", "text", "x_vector_only"}."""
        req = {
            "text": text, "language": config.TTS_LANGUAGE, "out_path": out_path,
            "seed": config.TTS_SEED if seed is None else seed,
        }
        if max_new_tokens:
            req["max_new_tokens"] = int(max_new_tokens)
        if ref is not None:
            req.update(ref_audio=ref["path"], ref_text=ref.get("text"), x_vector_only=bool(ref.get("x_vector_only")))
        else:
            req.update(speaker=speaker, instruct=instruct)
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
        self._log.close()
