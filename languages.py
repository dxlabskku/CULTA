"""
언어 설정 (source -> target 범용).

번역 방향은 한 곳에서 정한다.
  - 실행 옵션:  --source-lang ko --target-lang en   (이름/코드 모두 가능: ko, Korean, 한국어 ...)
  - 환경변수:   DUB_SOURCE_LANG, DUB_TARGET_LANG   (기본 en -> ko)
옵션은 content.setup_from_argv() 가 config/에이전트 import 전에 읽어서 set_pair() 로 반영한다.

언어를 추가하려면 LANGS 에 Lang 한 줄을 넣으면 된다.
  - rate      : 그 언어 TTS 의 초당 발화 단위 수 (더빙 길이 추정용 근사치. 실측해서 고치면 정확해진다)
  - counter   : 길이 단위 세는 방식 (hangul / kana_kanji / han / vowel)
  - spaceless : 띄어쓰기 없는 언어 (ja, zh). ASR 단어 병합/토큰화를 글자 단위로 한다
  - whisper   : Whisper language 값, tts : Qwen3-TTS language 값
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Lang:
    code: str
    name: str                    # 프롬프트에 들어가는 영어 이름
    whisper: str
    tts: str
    rate: float                  # 초당 발화 단위 수
    counter: str                 # hangul | kana_kanji | han | vowel
    unit_label: str              # Length Agent 프롬프트에 쓰는 단위 이름
    region: str                  # Cultural Agent: "a localization expert native to <region>"
    suffixes: tuple = ()         # run_srt --input-dir 에서 자막 파일을 찾는 접미사
    spaceless: bool = False
    register: str = "register (formal vs. informal address)"
    pronoun_example: str = ""    # 번역에서 피할 흔한 대명사 예시 (선택)
    address_example: str = ""    # Cultural Agent 에 주는 호칭 예시 (선택)
    multi_turn_example: str = ""  # 화자 전환 예시 (이 언어가 '번역 결과'일 때 쓴다)
    sample_turns: str = ""       # 화자 전환 예시 (이 언어가 '원문'일 때 쓴다)
    font: str = "NanumGothic"    # 자막 burn-in 폰트 이름 (fonts/ 폴더 또는 시스템 폰트)
    aliases: tuple = ()


LANGS = {l.code: l for l in [
    Lang("en", "English", "english", "English", 4.5, "vowel", "syllables", "the English-speaking world",
         (".eng.srt", ".en.srt"), register="register (formal vs. casual speech)",
         multi_turn_example="'-Coffee? -Thanks.'", sample_turns="-Coffee? -Thanks.",
         aliases=("eng", "english", "영어")),
    Lang("ko", "Korean", "korean", "Korean", 5.0, "hangul", "Hangul syllables", "Korea",
         (".ko.srt", ".kor.srt"), register="speech level (반말/존댓말)",
         pronoun_example="걔/그/그녀",
         address_example="e.g. 'she' = the speaker's mother -> 엄마/어머니 rather than 걔; 걔 is fine only for a peer or child",
         multi_turn_example="'-커피 줄까? -고마워.'", sample_turns="-커피 줄까? -고마워.",
         aliases=("kor", "korean", "한국어")),
    Lang("ja", "Japanese", "japanese", "Japanese", 7.0, "kana_kanji", "kana/kanji characters (morae)", "Japan",
         (".ja.srt", ".jpn.srt"), spaceless=True, register="speech level (plain form vs. polite です/ます form)",
         pronoun_example="彼/彼女",
         multi_turn_example="'-コーヒー飲む? -ありがとう。'", sample_turns="-コーヒー飲む? -ありがとう。",
         font="Noto Sans CJK JP", aliases=("jpn", "japanese", "일본어", "日本語")),
    Lang("zh", "Chinese", "chinese", "Chinese", 4.5, "han", "Chinese characters", "China",
         (".zh.srt", ".chi.srt", ".zho.srt"), spaceless=True, register="register (formal vs. colloquial)",
         pronoun_example="他/她",
         multi_turn_example="'-要咖啡吗？-谢谢。'", sample_turns="-要咖啡吗？-谢谢。",
         font="Noto Sans CJK SC", aliases=("chi", "zho", "chinese", "mandarin", "중국어", "中文")),
    Lang("es", "Spanish", "spanish", "Spanish", 6.0, "vowel", "syllables", "the Spanish-speaking world",
         (".es.srt", ".spa.srt"), register="register (tú vs. usted)",
         multi_turn_example="'-¿Café? -Gracias.'", sample_turns="-¿Café? -Gracias.",
         aliases=("spa", "spanish", "스페인어")),
    Lang("fr", "French", "french", "French", 5.5, "vowel", "syllables", "France",
         (".fr.srt", ".fre.srt", ".fra.srt"), register="register (tu vs. vous)",
         multi_turn_example="'-Un café ? -Merci.'", sample_turns="-Un café ? -Merci.",
         aliases=("fre", "fra", "french", "프랑스어")),
    Lang("de", "German", "german", "German", 4.5, "vowel", "syllables", "Germany",
         (".de.srt", ".ger.srt", ".deu.srt"), register="register (du vs. Sie)",
         multi_turn_example="'-Kaffee? -Danke.'", sample_turns="-Kaffee? -Danke.",
         aliases=("ger", "deu", "german", "독일어")),
    Lang("ru", "Russian", "russian", "Russian", 5.0, "vowel", "syllables", "Russia",
         (".ru.srt", ".rus.srt"), register="register (ты vs. вы)",
         multi_turn_example="'-Кофе? -Спасибо.'", sample_turns="-Кофе? -Спасибо.",
         aliases=("rus", "russian", "러시아어")),
    Lang("pt", "Portuguese", "portuguese", "Portuguese", 5.5, "vowel", "syllables", "the Portuguese-speaking world",
         (".pt.srt", ".por.srt"), register="register (tu/você vs. o senhor/a senhora)",
         multi_turn_example="'-Café? -Obrigado.'", sample_turns="-Café? -Obrigado.",
         aliases=("por", "portuguese", "포르투갈어")),
    Lang("it", "Italian", "italian", "Italian", 6.0, "vowel", "syllables", "Italy",
         (".it.srt", ".ita.srt"), register="register (tu vs. Lei)",
         multi_turn_example="'-Un caffè? -Grazie.'", sample_turns="-Un caffè? -Grazie.",
         aliases=("ita", "italian", "이탈리아어")),
]}

_BY_KEY = {}
for _l in LANGS.values():
    for _k in (_l.code, _l.name, *_l.aliases):
        _BY_KEY[_k.lower()] = _l


def resolve(key: str) -> Lang:
    """코드/이름/별칭 -> Lang. 모르는 값이면 지원 목록과 함께 에러."""
    lang = _BY_KEY.get((key or "").strip().lower())
    if lang is None:
        raise ValueError(f"지원하지 않는 언어 '{key}'. 가능: " + ", ".join(f"{l.code}({l.name})" for l in LANGS.values()))
    return lang


SOURCE: Lang = resolve(os.environ.get("DUB_SOURCE_LANG", "en"))
TARGET: Lang = resolve(os.environ.get("DUB_TARGET_LANG", "ko"))


def set_pair(source: str = None, target: str = None):
    """원문/번역 언어 지정. 환경변수에도 기록해서 하위 프로세스와 늦게 import 되는 모듈도 같은 값을 쓴다."""
    global SOURCE, TARGET
    if source:
        SOURCE = resolve(source)
    if target:
        TARGET = resolve(target)
    if SOURCE.code == TARGET.code:
        raise ValueError(f"원문과 번역 언어가 같습니다: {SOURCE.name}")
    os.environ["DUB_SOURCE_LANG"], os.environ["DUB_TARGET_LANG"] = SOURCE.code, TARGET.code


def add_args(p):
    g = p.add_argument_group("언어")
    g.add_argument("--source-lang", default=None, help="원문 언어 (코드/이름, 기본 en). 예: en, ko, ja, zh, es, fr, de")
    g.add_argument("--target-lang", default=None, help="번역/더빙 언어 (기본 ko)")


# ---------------------------------------------------------------------------
# 텍스트 처리 (언어별)
# ---------------------------------------------------------------------------
_WORD = re.compile(r"[^\W_]+")            # 유니코드 글자/숫자 덩어리
_HAS_TEXT = re.compile(r"[^\W_]")
_HANGUL = re.compile(r"[가-힣]")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[㐀-鿿]")
_LATIN_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_ASCII_NUM_WORD = re.compile(r"[A-Za-z0-9]+")
_VOWELS = re.compile(r"[aeiouyáàâäãåéèêëíìîïóòôöõúùûüýœæаеёиоуыэюя]+", re.I)


def has_text(text: str) -> bool:
    """말할 내용(글자/숫자)이 있는지. 효과음 기호만 있는 줄 거르기용."""
    return bool(_HAS_TEXT.search(text or ""))


def tokenize(text: str, lang: Lang = None) -> List[str]:
    """정렬/매칭용 토큰. 띄어쓰기 없는 언어는 글자 단위, 나머지는 단어 단위 (소문자)."""
    lang = lang or SOURCE
    t = (text or "").lower()
    if lang.spaceless:
        return [c for c in t if _HAS_TEXT.match(c)]
    return _WORD.findall(t)


def _count_vowel_syllables(text: str, code: str) -> int:
    n = 0
    for w in _LATIN_WORD.findall(text.lower()):
        groups = _VOWELS.findall(w)
        c = len(groups) - (1 if code == "en" and w.endswith("e") and len(groups) > 1 else 0)
        n += max(c, 1)
    return n


def count_units(text: str, lang: Lang = None) -> int:
    """발화 길이 단위 수 (한국어: 한글 음절, 일본어: 모라 근사, 중국어: 글자, 그 외: 음절 근사)."""
    lang = lang or TARGET
    text = text or ""
    digits = len(re.findall(r"\d+", text))
    if lang.counter == "hangul":
        return len(_HANGUL.findall(text))
    if lang.counter == "kana_kanji":
        return len(_KANA.findall(text)) + 2 * len(_HAN.findall(text)) + 2 * digits
    if lang.counter == "han":
        return len(_HAN.findall(text)) + 2 * digits
    return _count_vowel_syllables(text, lang.code) + 2 * digits


def estimate_duration(text: str, lang: Lang = None) -> float:
    """TTS 로 읽을 때 걸릴 시간(초) 추정."""
    lang = lang or TARGET
    n = count_units(text, lang)
    if lang.counter in ("hangul", "kana_kanji", "han"):
        # 숫자/영문이 섞인 경우를 위해 해당 문자가 아닌 단어도 대략 2단위로 친다
        n += 2 * len(_ASCII_NUM_WORD.findall(text or "")) if lang.counter == "hangul" else 0
    return n / lang.rate
