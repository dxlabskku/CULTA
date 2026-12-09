"""
화자 구분 (CSV에 화자 라벨이 없음).

단위는 "턴": 한 자막 행을 "-" 화자 전환 표기로 나눈 구간 (align.py의 rec["turns"]).
  1) 분리된 보컬(demucs)에서 턴 구간을 잘라 화자 임베딩(pyannote WeSpeaker ResNet34)을 뽑는다.
     (WavLM-base-plus-sv는 S01E01에서 모니카/레이첼 같은 여성 화자를 구분하지 못해 교체)
  2) SPK_MIN_SEC 이상인 턴만 average-linkage 계층 군집화(코사인 유사도 임계값)로 묶는다.
     같은 행의 서로 다른 턴은 서로 다른 화자라고 보고 병합을 금지한다 (cannot-link).
  3) 짧은 턴은 가장 가까운 화자 중심에 배정한다 (같은 행의 다른 턴이 쓴 화자는 피함).
  4) 긴 턴은 앞/뒤 절반 임베딩을 비교해서 턴 내부 화자 전환(대시 없이 합쳐진 대사)을 의심 표시한다.
     의심 턴은 참조 클립 후보에서 제외된다.

결과는 에피소드 캐시(speakers.json)에 저장하고, 턴 구간이 바뀌면 다시 계산한다.
"""

from __future__ import annotations

import gc
import json
import os
from typing import Dict, List, Tuple

import numpy as np

import audio_utils
import config
from data_loader import turn_uid

SR = 16000
_model = None
_fe = None


def _load():
    global _model
    if _model is None:
        from pyannote.audio import Model

        _model = Model.from_pretrained(config.SPK_MODEL_ID).to(config.DEVICE_MAP).eval()
    return _model


def unload():
    global _model
    _model = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def embed(wavs: List[np.ndarray]) -> np.ndarray:
    """16kHz mono 파형 목록 -> L2 정규화된 화자 임베딩 (N, D)."""
    import torch

    model = _load()
    out = []
    for y in wavs:
        if len(y) < SR // 2:  # 너무 짧은 구간은 0.5초까지 패딩
            y = np.pad(y, (0, SR // 2 - len(y)))
        x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))[None, None].to(model.device)
        with torch.no_grad():
            e = model(x)[0].float().cpu().numpy()
        out.append(e / (np.linalg.norm(e) + 1e-8))
    return np.stack(out) if out else np.zeros((0, 256), dtype=np.float32)


def _ahc(X: np.ndarray, cannot: np.ndarray, thr: float) -> np.ndarray:
    """cannot-link 제약이 있는 average-linkage 군집화. 반환: 각 행의 대표 인덱스 라벨."""
    n = len(X)
    NEG = -1e9
    S = (X @ X.T).astype(np.float64)
    np.fill_diagonal(S, NEG)
    C = cannot.copy()
    sizes = np.ones(n)
    active = np.ones(n, dtype=bool)
    labels = np.arange(n)
    while active.sum() > 1:
        M = np.where(C, NEG, S)
        M[~active, :] = NEG
        M[:, ~active] = NEG
        idx = int(np.argmax(M))
        i, j = divmod(idx, n)
        if M[i, j] < thr:
            break
        S[i, :] = (S[i, :] * sizes[i] + S[j, :] * sizes[j]) / (sizes[i] + sizes[j])
        S[:, i] = S[i, :]
        S[i, i] = NEG
        C[i, :] |= C[j, :]
        C[:, i] = C[i, :]
        sizes[i] += sizes[j]
        active[j] = False
        labels[labels == j] = i
    return labels


def cluster_episode(episode_utts, align_res: Dict[str, dict], vocals_path: str, season: int, episode: int) -> Dict:
    """
    align_res의 각 턴에 speaker_id / spk_sim / suspect_multi_speaker 를 채운다 (in-place).
    반환: {"speakers": {spk_id: {"n_turns", "total_sec"}}, "centroids": {spk_id: list}, ...}
    """
    cdir = audio_utils.episode_cache_dir(season, episode)
    cache_path = os.path.join(cdir, "speakers.json")

    # 대상 턴과 구간 서명
    turns: List[Tuple[str, str, dict]] = []  # (row uid, turn uid, turn)
    for u in episode_utts:
        r = align_res[u.uid]
        if r["status"] != "aligned":
            continue
        for t in r.get("turns", []):
            if t.get("start_ms") is not None:
                turns.append((u.uid, turn_uid(u.uid, t["turn_idx"]), t))
    signature = [[tu, t["start_ms"], t["end_ms"]] for _, tu, t in turns]
    params = [config.SPK_MODEL_ID, config.SPK_MIN_SEC, config.SPK_CLUSTER_THRESHOLD, config.SPK_SHORT_ASSIGN_MIN,
              config.SPK_CHANGE_MIN_SEC, config.SPK_CHANGE_THRESHOLD]

    cached = None
    if os.path.exists(cache_path):
        cached = json.load(open(cache_path, encoding="utf-8"))
        if cached.get("signature") != signature or cached.get("params") != params:
            cached = None

    if cached is None:
        cached = _compute(turns, vocals_path)
        cached["signature"] = signature
        cached["params"] = params
        json.dump(cached, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    for _, tu, t in turns:
        info = cached["turns"].get(tu, {})
        t["speaker_id"] = info.get("speaker_id")
        t["spk_sim"] = info.get("spk_sim")
        t["suspect_multi_speaker"] = info.get("suspect_multi_speaker", False)
        t["voice_rms"] = info.get("voice_rms")
    return cached


def _compute(turns, vocals_path: str) -> Dict:
    y_all = audio_utils.load_mono(vocals_path, SR)
    segs, halves, half_idx = [], [], []
    rms_list = []
    for k, (_, _, t) in enumerate(turns):
        a, b = int(t["start_ms"] / 1000 * SR), int(t["end_ms"] / 1000 * SR)
        y = y_all[a:max(b, a + 1)]
        segs.append(y)
        rms_list.append(audio_utils.rms(y))
        if (b - a) / SR >= config.SPK_CHANGE_MIN_SEC:
            h = int(len(y) * 0.45)
            halves += [y[:h], y[-h:]]
            half_idx.append(k)

    E = embed(segs)
    H = embed(halves) if halves else np.zeros((0, E.shape[1] if len(E) else 512))
    durs = np.array([len(s) / SR for s in segs])
    rms_arr = np.array(rms_list)

    # 1) 긴 턴 군집화 (cannot-link: 같은 행의 다른 턴)
    long_idx = [k for k in range(len(turns)) if durs[k] >= config.SPK_MIN_SEC and rms_arr[k] >= 1e-3]
    n = len(long_idx)
    cannot = np.zeros((n, n), dtype=bool)
    for a_i, ka in enumerate(long_idx):
        for b_i, kb in enumerate(long_idx):
            if a_i != b_i and turns[ka][0] == turns[kb][0]:
                cannot[a_i, b_i] = True
    raw = _ahc(E[long_idx], cannot, config.SPK_CLUSTER_THRESHOLD) if n else np.array([], dtype=int)

    # 크기순으로 spk_00, spk_01, ...
    groups: Dict[int, List[int]] = {}
    for a_i, lab in enumerate(raw):
        groups.setdefault(int(lab), []).append(long_idx[a_i])
    ordered = sorted(groups.values(), key=lambda g: -durs[g].sum())
    assign = {}
    centroids = {}
    for ci, members in enumerate(ordered):
        sid = f"spk_{ci:02d}"
        c = E[members].mean(axis=0)
        centroids[sid] = c / (np.linalg.norm(c) + 1e-8)
        for k in members:
            assign[k] = sid

    # 2) 짧은 턴 배정: 가장 가까운 중심 (같은 행 다른 턴의 화자는 피함).
    #    충분히 가깝지 않으면 단독 화자(solo_xxx)로 두고 자기 음성을 참조로 쓰게 한다.
    sids = list(centroids)
    Cm = np.stack([centroids[s] for s in sids]) if sids else None
    for k in range(len(turns)):
        if k in assign:
            continue
        if Cm is not None:
            sims = Cm @ E[k]
            taken = {assign.get(j) for j in range(len(turns)) if j != k and turns[j][0] == turns[k][0]}
            for ci in np.argsort(-sims):
                if sids[ci] not in taken and sims[ci] >= config.SPK_SHORT_ASSIGN_MIN:
                    assign[k] = sids[ci]
                    break
        if k not in assign:
            sid = f"solo_{k:03d}"
            centroids[sid] = E[k]
            assign[k] = sid

    # 3) 턴 내부 화자 전환 의심
    suspect = {}
    for h_i, k in enumerate(half_idx):
        sim = float(H[2 * h_i] @ H[2 * h_i + 1])
        suspect[k] = sim < config.SPK_CHANGE_THRESHOLD

    out_turns = {}
    for k, (_, tu, t) in enumerate(turns):
        sid = assign.get(k)
        out_turns[tu] = {
            "speaker_id": sid,
            "spk_sim": round(float(centroids[sid] @ E[k]), 3) if sid else None,
            "suspect_multi_speaker": bool(suspect.get(k, False)),
            "clustered": k in long_idx,
            "voice_rms": round(float(rms_arr[k]), 5),
        }
    speakers = {}
    for k, sid in assign.items():
        s = speakers.setdefault(sid, {"n_turns": 0, "total_sec": 0.0})
        s["n_turns"] += 1
        s["total_sec"] = round(s["total_sec"] + float(durs[k]), 2)
    unload()
    return {
        "turns": out_turns,
        "speakers": speakers,
        "centroids": {s: c.round(5).tolist() for s, c in centroids.items()},
    }
