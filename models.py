"""
HuggingFace 모델 로더 (싱글톤).

- TEXT_MODEL (EXAONE-4.5-33B): Translator / Cultural / Refinement / Reviewer / Length 역할 공용
- OMNI_MODEL (Qwen3-Omni-30B-A3B-Instruct): Visual Agent + Dubbing Planner
- ASR_MODEL (Whisper large-v3): 자막 타이밍 정렬용 단어 타임스탬프

두 모델 다 양자화 없이 bf16으로 올립니다 (요청사항). VRAM이 부족하면
config.TORCH_DTYPE / config.DEVICE_MAP 을 조정하세요.
TTS(Qwen3-TTS)는 transformers 버전 충돌로 별도 프로세스(tts_client.py)에서 돌립니다.
"""

from __future__ import annotations

import gc
import json
import re
from typing import List, Optional

import torch

import config

from transformers import AutoProcessor, AutoModelForImageTextToText

_text_model = None
_text_tokenizer = None
_omni_model = None
_omni_processor = None
_asr_model = None
_asr_processor = None


# ---------------------------------------------------------------------------
# Text model (EXAONE) - Translator / Cultural / Refinement / Reviewer 공용
# ---------------------------------------------------------------------------
def get_text_model():
    global _text_model, _text_tokenizer
    if _text_model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _text_tokenizer = AutoTokenizer.from_pretrained(
            config.TEXT_MODEL_ID, trust_remote_code=True
        )
        # _text_model = AutoModelForCausalLM.from_pretrained(
        #     config.TEXT_MODEL_ID,
        #     torch_dtype=getattr(torch, config.TORCH_DTYPE),
        #     device_map=config.DEVICE_MAP,
        #     trust_remote_code=True,
        # )

        _text_processor = AutoProcessor.from_pretrained(config.TEXT_MODEL_ID)

        _text_model = AutoModelForImageTextToText.from_pretrained(
            config.TEXT_MODEL_ID,
            torch_dtype=getattr(torch, config.TORCH_DTYPE),
            device_map="auto",
        )
        _text_model.eval()
    return _text_model, _text_tokenizer


def generate_text(
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = None,
    temperature: float = None,
) -> str:
    """EXAONE 채팅 템플릿으로 system+user 프롬프트를 넣고 생성 텍스트만 반환."""
    model, tokenizer = get_text_model()
    max_new_tokens = max_new_tokens or config.TEXT_GEN_MAX_NEW_TOKENS
    temperature = temperature if temperature is not None else config.TEXT_GEN_TEMPERATURE

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def generate_json(system_prompt: str, user_prompt: str, max_new_tokens: int = None) -> dict:
    """
    모델에게 JSON만 출력하도록 지시하고, 응답에서 첫 번째 JSON 객체를 파싱해서 반환.
    파싱 실패 시 {"_raw": text} 형태로 반환 (파이프라인에서 방어적으로 처리).
    """
    raw = generate_text(system_prompt, user_prompt, max_new_tokens=max_new_tokens)
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {"_raw": raw}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"_raw": raw}


# ---------------------------------------------------------------------------
# Omni model (Qwen3-Omni) - Visual + Audio 특징 추출
# ---------------------------------------------------------------------------
def get_omni_model():
    global _omni_model, _omni_processor
    if _omni_model is None:
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        try:
            _omni_model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                config.OMNI_MODEL_ID,
                dtype=getattr(torch, config.TORCH_DTYPE),
                device_map=config.DEVICE_MAP,
                attn_implementation=config.OMNI_ATTN_IMPLEMENTATION,
            )
        except Exception as e:
            # flash-attn 미설치 등으로 실패하면 sdpa로 폴백
            print(f"[models] flash_attention_2 로드 실패({e}), attn_implementation='sdpa'로 재시도합니다.")
            _omni_model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                config.OMNI_MODEL_ID,
                dtype=getattr(torch, config.TORCH_DTYPE),
                device_map=config.DEVICE_MAP,
                attn_implementation="sdpa",
            )
        _omni_processor = Qwen3OmniMoeProcessor.from_pretrained(config.OMNI_MODEL_ID)
        _omni_model.eval()
    return _omni_model, _omni_processor


def generate_omni_json(
    frame_paths: List[str],
    audio_path: Optional[str],
    text_prompt: str,
    max_new_tokens: int = None,
) -> dict:
    """
    이미지(프레임) N장 + 오디오 세그먼트 + 텍스트 프롬프트를 Qwen3-Omni에 넣고
    JSON 형태의 텍스트 응답만 받아서 파싱.
    """
    from qwen_omni_utils import process_mm_info

    model, processor = get_omni_model()
    max_new_tokens = max_new_tokens or config.OMNI_GEN_MAX_NEW_TOKENS

    content = [{"type": "image", "image": p} for p in frame_paths]
    if audio_path:
        content.append({"type": "audio", "audio": audio_path})
    content.append({"type": "text", "text": text_prompt})

    conversation = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True,
    )
    inputs = inputs.to(model.device, dtype=model.dtype)

    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_audio=False,
        )

    # generate 반환 형태가 (text_ids, audio) 또는 text_ids 단독일 수 있어 방어적으로 처리
    text_ids = gen[0] if isinstance(gen, (list, tuple)) else gen

    input_len = inputs["input_ids"].shape[-1]
    new_tokens = text_ids[:, input_len:]
    raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {"_raw": raw}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"_raw": raw}


# ---------------------------------------------------------------------------
# ASR model (Whisper) - 자막 타이밍 정렬
# ---------------------------------------------------------------------------
def get_asr_model():
    global _asr_model, _asr_processor
    if _asr_model is None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        _asr_processor = WhisperProcessor.from_pretrained(config.ASR_MODEL_ID)
        # fp16에서는 단어 타임스탬프(DTW) 계산에 NaN이 섞이는 경우가 있어 fp32로 올린다
        _asr_model = WhisperForConditionalGeneration.from_pretrained(
            config.ASR_MODEL_ID, dtype=torch.float32
        ).to(config.DEVICE_MAP).eval()
    return _asr_model, _asr_processor


def unload_asr():
    global _asr_model, _asr_processor
    _asr_model = _asr_processor = None
    gc.collect()
    torch.cuda.empty_cache()


def unload_omni():
    """TTS 단계 전에 Qwen3-Omni를 내려서 VRAM을 확보."""
    global _omni_model, _omni_processor
    _omni_model = _omni_processor = None
    gc.collect()
    torch.cuda.empty_cache()
