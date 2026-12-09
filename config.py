"""
전역 설정.
경로/모델 ID는 실제 GPU 서버 환경에 맞게 이 파일만 고치면 됩니다.
"""

import os
import shutil
import sys

import content  # 작품 설정 (--content / --title / --genre)
import languages  # 원문/번역 언어 (--source-lang / --target-lang)

# 모델 캐시 (컨테이너가 재생성되어도 남는 data-vol2). transformers import 전에 설정되어야 한다.
os.environ.setdefault("HF_HOME", "/home1/irteam/data-vol2/.cache/huggingface")


# ---------------------------------------------------------------------------
# 데이터 경로
# ---------------------------------------------------------------------------
# 데이터 경로는 코드에 두지 않는다. run.py 의 --video-root / --csv-path 옵션으로 지정한다.
DATA_ROOT = ""

# CSV(자막 등 메타데이터)는 video 폴더가 아니라 그 상위 Friends 폴더에 있음
DATASET_ROOT = os.path.dirname(DATA_ROOT)

# 자막(csv) 파일. 컬럼: season, episode, eng_start, eng_end(있으면 사용, 없으면 다음 줄
# eng_start로 보완), eng
SUBTITLE_CSV_PATH = None

# 시즌별 영상 폴더. "Friends_Season_{n}" 형태로 존재한다고 가정.
def video_dir_for_season(season: int) -> str:
    return os.path.join(DATA_ROOT, f"Friends_Season_{season}")

# 영상 파일 확장자 후보 (자막 폴더에는 .smi만 있고 영상은 없을 수 있으니, 여러 후보를 탐색)
VIDEO_EXTENSIONS = [".mp4", ".mkv", ".avi", ".m4v", ".wmv", ".mov"]

# CSV의 eng_start / eng_end 단위. "ms"(밀리초) 또는 "cs"(센티초, SMI 표준) 중 하나.
# Friends SMI 자막은 보통 ms 단위 Start 값을 그대로 쓰는 경우가 많아 기본값 ms.
TIMESTAMP_UNIT = "ms"  # "ms" | "cs"

# eng_end 컬럼이 없을 때, 마지막 발화에 대해 더해줄 기본 지속시간(ms)
DEFAULT_UTTERANCE_DURATION_MS = 2000


# ---------------------------------------------------------------------------
# 번역 설정
# ---------------------------------------------------------------------------
# 클립 영상 경로 지정: {episode 번호: 경로} (srt_loader / culture_loader 가 채운다)
CLIP_VIDEO_OVERRIDE = {}
CULTURE_VIDEO_DIR = ""   # run_culture.py --video-dir
CULTURE_LABEL_DIR = ""   # run_culture.py --label-dir

SOURCE_LANG = languages.SOURCE.name   # 실행 옵션 --source-lang / --target-lang (또는 DUB_SOURCE_LANG / DUB_TARGET_LANG)
TARGET_LANG = languages.TARGET.name   # 기본 English -> Korean. 지원 언어는 languages.py
NUM_CONTEXT_UTTERANCES = 5      # 1차 번역에 사용할 과거 발화 개수
NUM_FRAMES_PER_UTTERANCE = 3    # Visual Agent에 넣을 프레임 수
MAX_RETRY = 1                   # Reviewer가 no일 때 재시도 횟수 (요청사항: 1회만)


# ---------------------------------------------------------------------------
# 모델 설정 (전부 HuggingFace에서 로드)
# ---------------------------------------------------------------------------
TEXT_MODEL_ID = "LGAI-EXAONE/EXAONE-4.5-33B"          # Translator / Cultural / Refinement / Reviewer 공용
OMNI_MODEL_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"    # Visual+Audio 특징 추출

# dtype: 요청에 따라 양자화 없이 bf16 (full precision 계열)
TORCH_DTYPE = "bfloat16"
DEVICE_MAP = "cuda:0"

# Qwen3-Omni는 flash-attn 설치가 안 되어 있으면 "sdpa"로 낮춰서 재시도합니다. (models.py에서 처리)
OMNI_ATTN_IMPLEMENTATION = "flash_attention_2"

# 생성 파라미터
TEXT_GEN_MAX_NEW_TOKENS = 512
TEXT_GEN_TEMPERATURE = 0.3
OMNI_GEN_MAX_NEW_TOKENS = 512


# ffmpeg: conda env를 activate하지 않고 실행해도 찾을 수 있도록 현재 파이썬 env의 bin을 우선 사용
FFMPEG_BIN = shutil.which("ffmpeg") or os.path.join(sys.prefix, "bin", "ffmpeg")


# ---------------------------------------------------------------------------
# 타이밍 정렬 (align.py)
#   CSV 자막은 영상(BluRay)과 판본이 달라 시간이 계단식으로 밀리고, 영상에 없는 대사도 섞여 있음.
#   -> CSV의 영어 텍스트는 그대로 쓰고, 시간은 (1) mkv 내장 자막 (2) Whisper 단어 타임스탬프에
#      텍스트 정렬해서 다시 구한다. 어디에도 매칭되지 않는 대사는 "absent"로 두고 더빙하지 않는다.
# ---------------------------------------------------------------------------
ASR_MODEL_ID = "openai/whisper-large-v3"
ASR_WINDOW_SEC = 28.0           # Whisper 입력 창 (최대 30초). 경계는 보컬이 조용한 지점으로 잡는다.
ASR_WINDOW_SEARCH_SEC = 4.0     # 창 경계를 찾을 때 뒤로 탐색하는 범위
ALIGN_MIN_COVERAGE = 0.5        # 대사 단어 중 매칭된 비율 하한 (내장 자막 기준)
ALIGN_MIN_COVERAGE_ASR_ONLY = 0.6  # 내장 자막 없이 ASR만으로 정렬할 때의 하한
ALIGN_SRT_TOLERANCE_SEC = 1.0   # ASR 구간이 내장 자막 구간과 이만큼 벗어나도 허용
ALIGN_SEC_PER_MISSING_WORD = 0.25  # ASR이 놓친 앞/뒤 단어 1개당 구간을 늘리는 길이
ALIGN_WORD_MS_PER_CHAR = 120    # Whisper 단어 길이 상한 = 글자 수 * 이 값 + BASE
ALIGN_WORD_BASE_MS = 250
ALIGN_MIN_DUR_MS = 300          # 정렬된 발화 구간 최소 길이


# ---------------------------------------------------------------------------
# 소스 분리 (demucs) : 보컬(원본 대사) / 배경음(음악, 웃음소리, 효과음) 분리
# ---------------------------------------------------------------------------
DEMUCS_MODEL = "htdemucs"


# ---------------------------------------------------------------------------
# 화자 구분 (speaker_cluster.py)
#   CSV에 화자 정보가 없으므로, 턴(한 행 안의 "-" 화자 전환으로 나눈 단위)마다 분리된 보컬에서
#   화자 임베딩을 뽑아 에피소드 안에서 클러스터링한다. 같은 행의 서로 다른 턴은 다른 화자(cannot-link).
# ---------------------------------------------------------------------------
SPK_MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"
SPK_MIN_SEC = 1.0               # 이보다 짧은 턴은 클러스터링에서 빼고 나중에 가장 가까운 화자에 배정
# average-linkage 코사인 유사도 병합 하한. S01E01 기준 같은 행의 서로 다른 화자 쌍 유사도가
# 중앙값 0.13 / 90% 0.24 / 최대 0.29 라서 그 위로 잡음. 화자가 여러 클러스터로 쪼개지는 것은
# (같은 사람 목소리로 클론되므로) 괜찮지만, 다른 화자가 합쳐지면 엉뚱한 목소리가 되므로 보수적으로.
SPK_CLUSTER_THRESHOLD = 0.25
SPK_SHORT_ASSIGN_MIN = 0.15     # 짧은 턴을 화자 중심에 배정하는 유사도 하한. 미만이면 자기 음성을 참조로 쓰는 단독 화자
SPK_CHANGE_MIN_SEC = 2.5        # 턴 내부 화자 전환 검사 대상 최소 길이
SPK_CHANGE_THRESHOLD = 0.15     # 턴 앞/뒤 절반 임베딩 유사도가 이보다 낮으면 화자 전환 의심


# ---------------------------------------------------------------------------
# TTS (Qwen3-TTS)
#   qwen-tts는 transformers==4.57.3을 요구해 EXAONE-4.5용 transformers 5.x와 충돌한다.
#   그래서 chaewon_gpu를 base로 하는 오버레이 venv(.tts_venv, --system-site-packages)에서
#   tts_worker.py를 별도 프로세스로 띄워 사용한다.
#
#   VOICE_MODE
#     "clone"  : Base 모델 보이스 클론. 화자 클러스터별 원본 보컬 참조 클립 중
#                현재 턴의 감정/운율에 가장 가까운 클립을 골라 ICL 프롬프트로 쓴다 (ref_bank.py).
#                Base 모델은 instruct를 받지 않으므로 감정/운율은 참조 클립 선택으로 전달된다.
#     "preset" : 기존 CustomVoice 프리셋 목소리 + Planner instruct.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TTS_PYTHON = os.path.join(PROJECT_ROOT, ".tts_venv", "bin", "python")
VOICE_MODE = os.environ.get("DUB_VOICE_MODE", content.P["voice_mode"])  # 작품 설정 값, 환경변수로 덮어쓰기
TTS_MODEL_IDS = {
    "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "preset": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
}
TTS_MODEL_ID = TTS_MODEL_IDS[VOICE_MODE]
TTS_LANGUAGE = languages.TARGET.tts
TTS_SEED = 1234

# 참조 클립 (clone 모드)
REF_MIN_SEC = 2.0               # 단일 턴 참조 클립 길이 범위
REF_MAX_SEC = 12.0
REF_MIN_COVERAGE = 0.7          # 턴 단어 중 ASR 매칭 비율 하한 (ref_text 정확도)
REF_MIN_SNR_DB = 0.0            # 같은 구간 보컬 대 배경음(웃음/음악) 에너지 비 하한
REF_MIN_SPK_SIM = 0.35          # 화자 중심과의 유사도 하한 (클러스터 순도, WeSpeaker 코사인)
REF_POOL_SIZE = 12              # 화자당 감정/운율 매칭 후보 수
REF_CONCAT_TARGET_SEC = 3.0     # 후보가 없을 때 짧은 턴들을 이어 붙여 만드는 참조 길이
REF_ALLOW_SELF = True           # 현재 턴의 원본 음성 자체를 참조로 허용 (조건을 만족할 때)
REF_EMOTION_WEIGHT = 0.5        # 참조 선택 점수에서 감정 라벨 불일치 가중치
REF_SR = 24000

# clone(ICL) 생성 폭주 방지: 예상 길이 est(음절 기반) 대비
TTS_CODEC_HZ = 13               # Qwen3-TTS 12Hz 토크나이저 프레임률(약 12.5)을 여유 있게 반올림
CLONE_MAX_DUR_FACTOR = 2.5      # max_new_tokens = (est * 2.5 + 2초) * 13
CLONE_MAX_DUR_EXTRA_SEC = 2.0
CLONE_RUNAWAY_FACTOR = 2.0      # 생성 길이 > est * 2 + 2초 이면 폭주로 보고
CLONE_RUNAWAY_RETRY = 1         # 같은 참조로 시드를 바꿔 재생성할 횟수
REF_N_ALTERNATIVES = 2          # 그래도 폭주하면 바꿔 볼 차순위 참조 수 (그다음은 x-vector 모드)

# preset 모드 화자 프리셋. 내장 자막의 화자 라벨(SDH, 예: "MONICA:")이 있으면 캐릭터별 고정 목소리,
# 없으면 Dubbing Planner가 판단한 성별로 기본 목소리를 쓴다.
# (eric/dylan은 중국어 방언 화자라 제외)
CHARACTER_VOICES = dict(content.P["character_voices"])  # 작품 설정에서
DEFAULT_VOICES = {"male": "aiden", "female": "sohee", "unknown": "sohee"}


# ---------------------------------------------------------------------------
# 길이 맞추기 (duration-aware dubbing)
# ---------------------------------------------------------------------------
TARGET_UNITS_PER_SEC = languages.TARGET.rate  # 번역 언어 TTS 발화 속도 추정치 (한국어: Qwen3-TTS 실측 약 4.9음절/초). 값은 languages.py
DUR_TOLERANCE = 1.2             # 원본 발화 길이 대비 허용 배율 (이 안이면 그대로 사용)
DUR_EXTRA_SEC = 0.2             # 짧은 대사를 위한 여유 시간
MAX_TEMPO = 1.25                # 속도 보정(빠르게) 최대 배율. 넘으면 대사 재작성
MIN_TEMPO = 0.9                 # 너무 짧을 때 느리게 할 최소 배율
SLOW_DOWN_BELOW = 0.7           # 생성 길이가 원본의 이 비율보다 짧으면 느리게
NEXT_GAP_SEC = 0.1              # 다음 대사 시작 전 최소 간격
MAX_LENGTH_REWRITE = 2          # 길이 초과 시 대사 재작성 최대 횟수


# ---------------------------------------------------------------------------
# 합성 (mixer.py)
# ---------------------------------------------------------------------------
MIX_SAMPLE_RATE = 44100
CROSSFADE_SEC = 0.03            # 원본 보컬을 지울 때 경계 fade 길이
CLIP_PAD_SEC = 1.0              # 구간 실행(--from/--to) 시 앞뒤로 붙이는 여유

# 번역 자막 burn-in (dubbed_sub.mp4). 한글은 프로젝트에 포함한 NanumGothic 을 쓴다.
# 일본어/중국어는 CJK 폰트(Noto Sans CJK 등)가 시스템에 있거나 fonts/ 폴더에 있어야 한다. 폰트 이름은 languages.py
SUB_FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
SUB_FONT_NAME = languages.TARGET.font
SUB_STYLE = "FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1.5,Shadow=0,MarginV=18"


# ---------------------------------------------------------------------------
# 출력 경로
# ---------------------------------------------------------------------------
OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
# 에피소드 단위 캐시 (내장 자막, 소스 분리, ASR, 정렬 결과). 실행 간 재사용.
CACHE_ROOT = os.path.join(OUTPUT_ROOT, "_cache")
# 발화 1개당 JSON 1개가 저장되는 폴더
PER_UTTERANCE_DIR_NAME = "per_utterance"
# 전체 실행 결과를 모은 jsonl / csv 파일명
SUMMARY_JSONL_NAME = "summary.jsonl"
SUMMARY_CSV_NAME = "summary.csv"
RUN_META_NAME = "run_meta.json"
