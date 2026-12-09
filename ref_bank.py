"""
보이스 클론 참조 클립 뱅크 (VOICE_MODE="clone").

Qwen3-TTS Base 모델은 instruct를 받지 않는다. ICL 모드(ref_audio + ref_text)에서는 참조 음성의
음색뿐 아니라 억양/감정/에너지도 이어받으므로, 감정/운율은 "어떤 참조 클립을 쓰느냐"로 전달한다.

  1) 후보: 화자 클러스터(speaker_cluster.py)별로 깨끗한 단일 화자 턴
     - 길이 REF_MIN_SEC~REF_MAX_SEC, ASR 단어 매칭률 >= REF_MIN_COVERAGE (ref_text가 실제 발화와 일치해야 함)
     - 턴 내부 화자 전환 의심 아님, 화자 중심 유사도 >= REF_MIN_SPK_SIM
     - 보컬 대 배경음(웃음소리/음악) 에너지 비 >= REF_MIN_SNR_DB
     품질 점수 상위 REF_POOL_SIZE개를 화자별 풀로 둔다.
  2) 선택: 대상 턴의 원본 운율(화자 평균 대비 상대 음높이, 음높이 폭, 에너지, 말속도)과
     Dubbing Planner 감정 라벨에 가장 가까운 후보. 대상 턴 자체가 후보 조건을 만족하면 그것도 후보.
  3) 화자에 후보가 없으면 그 화자의 짧은 턴들을 이어 붙여 REF_CONCAT_TARGET_SEC 이상의 참조를 만든다.
     그래도 1초가 안 되면 x-vector(음색만) 모드로 쓴다.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

import audio_utils
import config
from data_loader import turn_uid

_FEAT_SCALE = {"rel_st": 2.0, "range_st": 4.0, "rms_db": 6.0, "rate": 2.0}


def _snr_db(v: np.ndarray, b: np.ndarray) -> float:
    return 20 * math.log10((audio_utils.rms(v) + 1e-8) / (audio_utils.rms(b) + 1e-8))


class RefBank:
    def __init__(self, episode_utts, align_res: Dict[str, dict], vocals_path: str, bg_path: str,
                 out_dir: str, season: int, episode: int,
                 plans: Optional[Dict[str, dict]] = None, acoustics: Optional[Dict[str, dict]] = None):
        self.sr = config.REF_SR
        self.ref_dir = os.path.join(out_dir, "refs")
        os.makedirs(self.ref_dir, exist_ok=True)
        self.plans = plans or {}
        self.acoustics = dict(acoustics or {})
        self.vocals = audio_utils.load_mono(vocals_path, self.sr)
        bg = audio_utils.load_mono(bg_path, self.sr)

        # 모든 정렬 턴 정보
        self.turns: Dict[str, dict] = {}
        for u in episode_utts:
            r = align_res[u.uid]
            if r["status"] != "aligned":
                continue
            multi = len(r.get("turns", [])) > 1
            for t in r.get("turns", []):
                if t.get("start_ms") is None or not t.get("speaker_id"):
                    continue
                tu = turn_uid(u.uid, t["turn_idx"])
                a, b = self._idx(t["start_ms"]), self._idx(t["end_ms"])
                dur = (b - a) / self.sr
                snr = _snr_db(self.vocals[a:b], bg[a:b]) if b > a else -99.0
                sim = t.get("spk_sim") or 0.0
                self.turns[tu] = {
                    "tuid": tu, "text": t["text"], "start_ms": t["start_ms"], "end_ms": t["end_ms"], "dur": dur,
                    "speaker_id": t["speaker_id"], "spk_sim": sim, "coverage": t.get("coverage_asr", 0.0),
                    "suspect": bool(t.get("suspect_multi_speaker")), "multi_row": multi, "snr_db": round(snr, 1),
                    "quality": sim + 0.01 * min(max(snr, 0.0), 20.0) - (0.1 if multi else 0.0),
                }
        del bg

        # 화자별 후보 풀
        self.pools: Dict[str, List[str]] = {}
        for tu, info in self.turns.items():
            if self._qualifies(info):
                self.pools.setdefault(info["speaker_id"], []).append(tu)
        for sid in self.pools:
            self.pools[sid].sort(key=lambda x: -self.turns[x]["quality"])
            self.pools[sid] = self.pools[sid][:config.REF_POOL_SIZE]

        # 후보 운율 측정 (캐시)
        self._acoustics_cache_path = os.path.join(audio_utils.episode_cache_dir(season, episode), "ref_acoustics.json")
        cache = {}
        if os.path.exists(self._acoustics_cache_path):
            cache = json.load(open(self._acoustics_cache_path, encoding="utf-8"))
        tmp = os.path.join(self.ref_dir, "_tmp_measure.wav")
        for tus in self.pools.values():
            for tu in tus:
                if tu in self.acoustics:
                    continue
                info = self.turns[tu]
                key = f"{tu}:{info['start_ms']}:{info['end_ms']}"
                if key not in cache:
                    sf.write(tmp, self._seg(info), self.sr)
                    cache[key] = audio_utils.measure_prosody(tmp, info["text"], info["dur"])
                self.acoustics[tu] = cache[key]
        if os.path.exists(tmp):
            os.remove(tmp)
        json.dump(cache, open(self._acoustics_cache_path, "w", encoding="utf-8"), ensure_ascii=False)

        # 화자별 음높이 기준값 (상대 음높이 계산용)
        self.spk_pitch: Dict[str, float] = {}
        by_spk: Dict[str, List[float]] = {}
        for tu, ac in self.acoustics.items():
            info = self.turns.get(tu)
            if info and ac and ac.get("pitch_median_hz"):
                by_spk.setdefault(info["speaker_id"], []).append(ac["pitch_median_hz"])
        for sid, ps in by_spk.items():
            self.spk_pitch[sid] = float(np.median(ps))

        self._concat_cache: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    def _idx(self, ms) -> int:
        return max(int(ms / 1000 * self.sr), 0)

    def _seg(self, info) -> np.ndarray:
        return self.vocals[self._idx(info["start_ms"]):self._idx(info["end_ms"])]

    @staticmethod
    def _qualifies(info) -> bool:
        return (config.REF_MIN_SEC <= info["dur"] <= config.REF_MAX_SEC
                and info["coverage"] >= config.REF_MIN_COVERAGE
                and not info["suspect"]
                and info["spk_sim"] >= config.REF_MIN_SPK_SIM
                and info["snr_db"] >= config.REF_MIN_SNR_DB)

    def _features(self, tu: str, ac: Optional[dict]) -> dict:
        if not ac:
            return {}
        sid = self.turns[tu]["speaker_id"] if tu in self.turns else None
        f = {}
        base = self.spk_pitch.get(sid)
        if ac.get("pitch_median_hz") and base:
            f["rel_st"] = 12 * math.log2(ac["pitch_median_hz"] / base)
        if ac.get("pitch_range_semitones") is not None:
            f["range_st"] = ac["pitch_range_semitones"]
        if ac.get("rms_db") is not None:
            f["rms_db"] = ac["rms_db"]
        if ac.get("syllables_per_sec") is not None:
            f["rate"] = ac["syllables_per_sec"]
        return f

    @staticmethod
    def _emotion_mismatch(p: Optional[dict], q: Optional[dict]) -> Optional[float]:
        if not p or not q or not p.get("confidence") or not q.get("confidence"):
            return None
        ep, eq = p.get("emotion", {}), q.get("emotion", {})
        m = 0.0 if ep.get("primary") == eq.get("primary") else 1.0
        try:
            m += abs(float(ep.get("intensity", 0.3)) - float(eq.get("intensity", 0.3)))
        except (TypeError, ValueError):
            pass
        sp, sq = p.get("speaking_style", {}), q.get("speaking_style", {})
        if sp.get("volume") and sq.get("volume") and sp["volume"] != sq["volume"]:
            m += 0.5
        return m

    # ------------------------------------------------------------------
    def _write_single(self, tu: str) -> str:
        path = os.path.join(self.ref_dir, f"{tu}.wav")
        if not os.path.exists(path):
            sf.write(path, self._seg(self.turns[tu]), self.sr)
        return path

    def _concat_ref(self, sid: str, target_tu: str) -> dict:
        if sid in self._concat_cache:
            return self._concat_cache[sid]
        cands = [i for i in self.turns.values()
                 if i["speaker_id"] == sid and not i["suspect"] and i["dur"] >= 0.5 and i["coverage"] >= 0.5]
        if not cands and target_tu in self.turns:
            cands = [self.turns[target_tu]]
        cands.sort(key=lambda i: -i["quality"])
        pieces, texts, total = [], [], 0.0
        gap = np.zeros(int(0.2 * self.sr), dtype=np.float32)
        for i in cands[:6]:
            pieces += [self._seg(i), gap]
            texts.append(i["text"])
            total += i["dur"]
            if total >= config.REF_CONCAT_TARGET_SEC:
                break
        ref = {"kind": "none", "path": None, "text": None, "x_vector_only": True, "ref_dur": 0.0, "members": []}
        if pieces:
            path = os.path.join(self.ref_dir, f"concat_{sid}.wav")
            sf.write(path, np.concatenate(pieces[:-1]), self.sr)
            xvec = total < 1.0
            ref = {"kind": "concat" if not xvec else "xvector", "path": path,
                   "text": None if xvec else " ".join(texts), "x_vector_only": xvec,
                   "ref_dur": round(total, 2), "members": [i["tuid"] for i in cands[:len(texts)]]}
        self._concat_cache[sid] = ref
        return ref

    def select(self, target_tu: str, speaker_id: Optional[str], plan: Optional[dict],
               acoustics: Optional[dict]) -> dict:
        """대상 턴에 쓸 참조 클립. 반환: {kind, ref_id, path, text, x_vector_only, score, ...}"""
        if not speaker_id:
            return {"kind": "none", "path": None, "text": None, "x_vector_only": True}
        pool = list(self.pools.get(speaker_id, []))
        if config.REF_ALLOW_SELF and target_tu in self.turns and self._qualifies(self.turns[target_tu]) \
                and target_tu not in pool:
            pool.append(target_tu)
        if acoustics and target_tu not in self.acoustics:
            self.acoustics[target_tu] = acoustics
        if not pool:
            ref = dict(self._concat_ref(speaker_id, target_tu))
            ref["ref_id"] = f"concat_{speaker_id}"
            if ref.get("path") and not ref.get("x_vector_only"):
                ref["alternatives"] = [{"kind": "xvector", "ref_id": ref["ref_id"], "path": ref["path"],
                                        "ref_dur": ref.get("ref_dur"), "text": None, "x_vector_only": True}]
            return ref

        tf = self._features(target_tu, acoustics)
        scored = []
        for tu in pool:
            cf = self._features(tu, self.acoustics.get(tu))
            dist = sum(abs(tf[k] - cf[k]) / s for k, s in _FEAT_SCALE.items() if k in tf and k in cf)
            emo = self._emotion_mismatch(plan, self.plans.get(tu))
            score = -dist - (config.REF_EMOTION_WEIGHT * emo if emo is not None else 0.0) \
                + 0.5 * self.turns[tu]["quality"]
            scored.append((score, tu, {"prosody_dist": round(dist, 3), "emotion_mismatch": emo,
                                       "quality": round(self.turns[tu]["quality"], 3)}))
        scored.sort(key=lambda x: -x[0])

        def as_ref(score, tu, parts):
            info = self.turns[tu]
            return {
                "kind": "self" if tu == target_tu else "single", "ref_id": tu,
                "path": self._write_single(tu), "text": info["text"], "x_vector_only": False,
                "ref_dur": round(info["dur"], 2), "score": round(score, 3), **parts,
                "ref_emotion": (self.plans.get(tu) or {}).get("emotion"),
            }

        best = as_ref(*scored[0])
        # ICL 생성이 이 참조로 멈추지 않을 때(폭주) 쓸 대체 참조: 차순위 후보 -> 1순위 음색만(x-vector)
        alts = [as_ref(*s) for s in scored[1:1 + config.REF_N_ALTERNATIVES]]
        alts.append({**{k: best[k] for k in ("ref_id", "path", "ref_dur")},
                     "kind": "xvector", "text": None, "x_vector_only": True})
        best["alternatives"] = alts
        return best

    def summary(self) -> dict:
        return {sid: {"pool": len(p), "pitch_hz": self.spk_pitch.get(sid)} for sid, p in self.pools.items()}
