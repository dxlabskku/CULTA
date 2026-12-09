"""
Qwen3-TTS 워커 프로세스 (.tts_venv 의 python으로 실행: transformers==4.57.3).

메인 파이프라인(chaewon_gpu, transformers 5.x)과 버전이 충돌하므로 별도 프로세스로 띄우고
stdin/stdout으로 JSON 한 줄씩 주고받는다. qwen_tts가 stdout에 경고를 찍기 때문에
응답 줄은 "@@JSON " 접두어로 구분한다.

모델 종류는 로드한 체크포인트로 결정된다.
  - CustomVoice : {"text", "language", "speaker", "instruct", "out_path", "seed"}
  - Base (clone): {"text", "language", "ref_audio", "ref_text", "x_vector_only", "out_path", "seed"}
                  참조별 voice_clone_prompt는 캐시해서 재사용한다.
                  응답에 생성 음성과 참조 음성의 화자 임베딩 코사인 유사도(spk_sim)를 함께 준다.
  - {"cmd": "quit"}
응답: {"ok": true, "sr", "duration", ["spk_sim"]} / {"ok": false, "error"}
"""

import json
import random
import sys

import librosa
import numpy as np
import soundfile as sf
import torch


def emit(obj):
    sys.stdout.write("@@JSON " + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    model_id = sys.argv[1]
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(model_id, device_map="cuda:0", dtype=torch.bfloat16)
    mtype = model.model.tts_model_type
    speakers = []
    if mtype != "base":
        speakers = model.get_supported_speakers()
    emit({"ready": True, "model_type": mtype, "speakers": speakers})

    prompt_cache = {}

    def spk_embedding(wav, sr):
        target = model.model.speaker_encoder_sample_rate
        if sr != target:
            wav = librosa.resample(y=wav.astype(np.float32), orig_sr=int(sr), target_sr=target)
        e = model.model.extract_speaker_embedding(audio=np.ascontiguousarray(wav, dtype=np.float32), sr=target)
        e = e.float().flatten().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-8)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        try:
            seed = req.get("seed")
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
            out = {"ok": True}
            if mtype == "base":
                xvec = bool(req.get("x_vector_only"))
                key = (req["ref_audio"], req.get("ref_text") or "", xvec)
                if key not in prompt_cache:
                    items = model.create_voice_clone_prompt(
                        ref_audio=req["ref_audio"], ref_text=req.get("ref_text") or None, x_vector_only_mode=xvec,
                    )
                    ref_wav, ref_sr = sf.read(req["ref_audio"], dtype="float32")
                    if ref_wav.ndim > 1:
                        ref_wav = ref_wav.mean(axis=1)
                    prompt_cache[key] = (items, spk_embedding(ref_wav, ref_sr))
                items, ref_emb = prompt_cache[key]
                gen_kw = {}
                if req.get("max_new_tokens"):  # ICL이 종료 토큰을 놓치고 길게 이어 말하는 것을 막는 상한
                    gen_kw["max_new_tokens"] = int(req["max_new_tokens"])
                wavs, sr = model.generate_voice_clone(
                    text=req["text"], language=req.get("language", "Korean"), voice_clone_prompt=items, **gen_kw,
                )
                if len(wavs[0]) > sr // 4:
                    out["spk_sim"] = round(float(spk_embedding(wavs[0], sr) @ ref_emb), 4)
            else:
                wavs, sr = model.generate_custom_voice(
                    text=req["text"],
                    language=req.get("language", "Korean"),
                    speaker=req["speaker"],
                    instruct=req.get("instruct") or "",
                )
            sf.write(req["out_path"], wavs[0], sr)
            out.update(sr=sr, duration=len(wavs[0]) / sr)
            emit(out)
        except Exception as e:  # 한 문장 실패로 워커 전체가 죽지 않도록
            emit({"ok": False, "error": repr(e)})


if __name__ == "__main__":
    main()
