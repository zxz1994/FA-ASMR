# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 多视角声学特征、Numba CTC 切片验证与纯声学同步段对齐。"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchaudio

logger = logging.getLogger(__name__)

try:
    import numba as _nb
    _HAS_NUMBA = True
except Exception as _nb_err:
    _nb = None
    _HAS_NUMBA = False
    _nb_msg = f"  ⚠ [align_multiperspective] Numba 不可用 ({type(_nb_err).__name__}: {_nb_err})，已降级为纯 Python 执行（速度将明显下降）"
    logger.warning(_nb_msg)
    try:
        print(_nb_msg, file=sys.stderr)
    except Exception:
        pass

from fa_asmr.aligners.align_acoustic import FRAME_SEC
from fa_asmr.aligners.align_utils import _format_time
from fa_asmr.text.ono_block_corpus import is_spoken_interjection

def _njit_cache(fn: Callable) -> Callable:
    """Use numba.njit(cache=True, nogil=True) when available; otherwise fall back cleanly to Python/NumPy."""
    if _HAS_NUMBA:
        return _nb.njit(cache=True, nogil=True)(fn)
    return fn


_NUMBA_WARMED_UP = False


_CACHED_TOKENIZER_DICT: Optional[Dict[str, int]] = None


def _get_tokenizer_dict(ctx: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """Retrieve MMS-FA tokenizer dictionary cleanly with module-level caching."""
    global _CACHED_TOKENIZER_DICT
    if ctx is not None and isinstance(ctx.get("tokenizer"), object):
        tok = ctx.get("tokenizer")
        if hasattr(tok, "dictionary"):
            return tok.dictionary
    if _CACHED_TOKENIZER_DICT is None:
        _CACHED_TOKENIZER_DICT = torchaudio.pipelines.MMS_FA.get_tokenizer().dictionary
    return _CACHED_TOKENIZER_DICT


def _norm_spk(raw_sp: Any) -> str:
    """Normalize speaker metadata (str, tuple, list, or empty) into a stable string key."""
    if isinstance(raw_sp, (tuple, list)):
        parts = [str(x).strip().lstrip("　") for x in raw_sp if str(x).strip()]
        return "/".join(parts) if parts else "UNK"
    s = str(raw_sp or "").strip().lstrip("　")
    return s if s else "UNK"


def _load_audio_16k_once(audio_file_path: str | Path) -> Tuple[torch.Tensor, np.ndarray]:
    """Load and resample audio once into 16kHz tensor (for MMS-FA) and (2, N) float32 numpy (for STFT)."""
    try:
        from fa_asmr.core.audio_io import load_audio_torch
        wav, sr = load_audio_torch(audio_file_path)
        if wav.numel() == 0 or wav.shape[-1] == 0:
            raise ValueError("音频波形为空（0 采样）")
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.shape[0] > 2:
            wav = wav[:2]
        if int(sr) != 16000:
            wav = torchaudio.functional.resample(wav, int(sr), 16000)
        wav = wav.float()
        stereo_wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav
        return wav, stereo_wav.detach().cpu().numpy().astype(np.float32)
    except Exception as e:
        raise RuntimeError(
            f"加载双视角音频失败 ({audio_file_path}): {type(e).__name__}: {e}"
        ) from e


def _load_stereo_16k(audio_file_path: str | Path) -> Optional[np.ndarray]:
    """Load audio as 16kHz float32 (2, N) numpy array for pure-audio STFT solo detection."""
    _, stereo_np = _load_audio_16k_once(audio_file_path)
    return stereo_np


# ══════════════════════════════════════════════════════════════════════════
#  0. 轻量声学特征工具与 STFT 单声源并发检测器
# ══════════════════════════════════════════════════════════════════════════

def _is_pure_sfx_clause(
    surface: str,
    tokens: Optional[Sequence[str]] = None,
    tok_dict: Optional[Dict[str, int]] = None,
) -> bool:
    """识别纯拟声/吻声/喘息短句，仅用于 Step 4 锚点隔离（绝不从主视角剔除）。"""
    if surface and is_spoken_interjection(surface):
        return False
    s = re.sub(r"[\s…〜～ー・、。！？!?\.,♡♥♪()（）]+", "", str(surface or ""))
    if s and re.fullmatch(
        r"(?:ちゅ|ちゅっ|ちゅぱ|ちゅる|ちゅぅ|じゅ|じゅる|じゅぼ|ずぼ|れろ|れりゅ|ねりゅ|ねぢゅ|れぢゅ|ぺろ|ぴちゃ|くちゅ|ぐちゅ|ごっくん|んちゅ|んっ|んぁ|んふ|んは|はぁ|はぅ|あぁ|ぁっ|ぁぁ|っ|あっ|ふぅ|ぅっ|くぅ|きゅ|びゅ|ぴゅ|ぷは|ぼっ|ずぶ)+[っぅぁぃぇぉー〜]*",
        s,
    ):
        return True
    if tokens:
        t_dict = tok_dict if tok_dict is not None else _get_tokenizer_dict()
        t_clean = [t for t in tokens if any(c in t_dict for c in t)]
        if len(t_clean) <= 1:
            return True
    return False



from fa_asmr.aligners.multispeaker_acoustic import (  # noqa: F401
    _AudioSoloChecker,
    _unmasked_clause_mean_score,
    build_cooperative_stereo_emission,
)
def compute_phoneme_advantage_matrix(coop_np: np.ndarray, acoustic_ctx: Dict[str, Any]) -> np.ndarray:
    """计算相对于背景有效音素中位数的逐帧音素净优势矩阵。"""
    blank = int(acoustic_ctx.get("blank", 0))
    ignored = set(acoustic_ctx.get("ignored_classes", ()))
    valid_cls = [c for c in range(coop_np.shape[1]) if c != blank and c not in ignored]
    adv = coop_np - np.median(coop_np[:, valid_cls], axis=1, keepdims=True)
    if "emission_L" in acoustic_ctx and "emission_R" in acoustic_ctx:
        for ch_k in ("emission_L", "emission_R"):
            em_ch = acoustic_ctx[ch_k][0].detach().cpu().numpy()
            adv = np.maximum(adv, em_ch - np.median(em_ch[:, valid_cls], axis=1, keepdims=True))
    return adv.astype(np.float32)


def _prep_phoneme_probs(coop_np: np.ndarray, ctx: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """预处理L2归一化非Blank音素概率矩阵与激活帧掩码。"""
    blank = int(ctx.get("blank", 0))
    ignored = set(ctx.get("ignored_classes", ()))
    valid_cls = [c for c in range(coop_np.shape[1]) if c != blank and c not in ignored]
    logp = np.clip(coop_np[:, valid_cls], -7.5, 0.0)
    act = np.max(logp, axis=1) > -3.8
    exp_p = np.exp(logp - np.max(logp, axis=1, keepdims=True))
    norm_p = exp_p / (np.linalg.norm(exp_p, axis=1, keepdims=True) + 1e-8)
    return norm_p.astype(np.float32), act


def _active_phoneme_sim(
    norm_src: np.ndarray,
    act_src: np.ndarray,
    tgt_channels: Sequence[Tuple[np.ndarray, np.ndarray]],
    st_src: float,
    en_src: float,
    dt_src_to_tgt: float,
    pad_steps: int = 15,
) -> float:
    """在 ±pad_steps 帧微抖动范围内测算局部发声窗跨视角活跃音素余弦相似度。"""
    f_st = int(round(st_src / FRAME_SEC))
    f_en = int(round(en_src / FRAME_SEC))
    wf = max(1, f_en - f_st)
    pad_f = 5 if wf < 20 else 0
    f0 = max(0, f_st - pad_f)
    wf_p = wf + 2 * pad_f
    if f0 + wf_p > norm_src.shape[0]:
        return 0.0
    act_s = act_src[f0 : f0 + wf_p]
    n_s = int(np.sum(act_s))
    if n_s == 0:
        return 0.0
    p_s = norm_src[f0 : f0 + wf_p]
    shift_f = int(round(dt_src_to_tgt / FRAME_SEC))
    best = 0.0
    for norm_t, act_t_all in tgt_channels:
        t_len = norm_t.shape[0]
        for df in range(-pad_steps, pad_steps + 1):
            ft = f0 + shift_f + df
            if ft < 0 or ft + wf_p > t_len:
                continue
            act_t = act_t_all[ft : ft + wf_p]
            n_t = int(np.sum(act_t))
            both = act_s & act_t
            n_both = int(np.sum(both))
            if n_both < 1:
                continue
            cos = np.sum(p_s[both] * norm_t[ft : ft + wf_p][both], axis=1)
            ov = min(1.0, float(n_both) / max(1.0, 0.5 * (n_s + n_t)))
            best = max(best, float(np.mean(cos)) * ov)
    return best


_EMPTY_F2D = np.empty((0, 0), dtype=np.float32)


@_njit_cache
def _run_ctc_dp_nb(
    sl_em: np.ndarray,
    sl_adv: np.ndarray,
    has_fg: bool,
    sl_fg: np.ndarray,
    tid_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute local CTC step/stay score matrices for one channel slice."""
    W = sl_em.shape[0]
    M = tid_arr.shape[0]
    char_em = np.empty((W, M), dtype=np.float32)
    step_score = np.empty((W, M), dtype=np.float32)
    stay_score = np.empty((W, M), dtype=np.float32)
    f060 = np.float32(0.60)
    f040 = np.float32(0.40)
    f200 = np.float32(2.0)
    f180 = np.float32(1.80)
    f012 = np.float32(0.12)
    f005 = np.float32(0.05)

    for t in range(W):
        b_stay = sl_em[t, 0] - f012
        for m in range(M):
            tid = tid_arr[m]
            ce = sl_em[t, tid]
            char_em[t, m] = ce
            st_sc = f060 * ce + f040 * (sl_adv[t, tid] - f200)
            if has_fg:
                st_sc -= f180 * sl_fg[t, tid]
            step_score[t, m] = st_sc
            stay_score[t, m] = (st_sc if st_sc >= b_stay else b_stay) - f005

    return char_em, step_score, stay_score, sl_em


@_njit_cache
def _eval_ctc_channel_nb(
    sl_em: np.ndarray,
    sl_adv: np.ndarray,
    has_fg: bool,
    sl_fg: np.ndarray,
    tid_arr: np.ndarray,
    expected_mid_f: float,
    min_dur_f: int,
    max_dur_f: int,
    max_m0_span: int,
    dur_home: float,
    frame_sec: float,
) -> Tuple[bool, float, int, int, float, float, float, float]:
    """Evaluate local CTC Viterbi alignment for one channel and return summary metrics."""
    W = sl_em.shape[0]
    M = tid_arr.shape[0]
    char_em, step_score, stay_score, _ = _run_ctc_dp_nb(sl_em, sl_adv, has_fg, sl_fg, tid_arr)

    dp = np.full((W, M), np.float32(-1e9), dtype=np.float32)
    bp = np.zeros((W, M), dtype=np.int32)
    s0 = np.zeros((W, M), dtype=np.int32)
    for t in range(W):
        dp[t, 0] = step_score[t, 0]
        s0[t, 0] = t

    for t in range(1, W):
        ext0 = dp[t - 1, 0] + stay_score[t, 0]
        fresh0 = step_score[t, 0]
        if ext0 >= fresh0 and (t - s0[t - 1, 0]) <= max_m0_span:
            dp[t, 0] = ext0
            bp[t, 0] = 0
            s0[t, 0] = s0[t - 1, 0]
        else:
            dp[t, 0] = fresh0
            bp[t, 0] = -1
            s0[t, 0] = t
        for m in range(1, M):
            c_stay = dp[t - 1, m] + stay_score[t, m]
            c_step = dp[t - 1, m - 1] + step_score[t, m]
            if c_step >= c_stay:
                dp[t, m] = c_step
                bp[t, m] = m - 1
                s0[t, m] = s0[t - 1, m - 1]
            else:
                dp[t, m] = c_stay
                bp[t, m] = m
                s0[t, m] = s0[t - 1, m]

    best_t1 = -1
    best_obj = -1e18
    for t1 in range(M - 1, W):
        t0_c = s0[t1, M - 1]
        span = t1 - t0_c + 1
        if span < min_dur_f or span > max_dur_f:
            continue
        dur_cand = span * frame_sec
        if dur_cand < 0.15:
            dur_cand = 0.15
        mid_f = 0.5 * (t0_c + t1)
        obj = (
            float(dp[t1, M - 1]) / float(span)
            - 0.08 * abs(mid_f - expected_mid_f) * frame_sec
            - 0.25 * abs(np.log(dur_cand / dur_home))
        )
        if obj > best_obj:
            best_obj = obj
            best_t1 = t1

    if best_t1 < 0:
        return False, -99.0, 0, 0, -10.0, -10.0, -10.0, 0.0

    has_f = np.zeros(M, dtype=np.uint8)
    max_em = np.full(M, np.float32(-1e9), dtype=np.float32)
    max_av = np.full(M, np.float32(-1e9), dtype=np.float32)
    m0_min_t = W
    t_cur = best_t1
    m_cur = M - 1
    while t_cur >= 0 and m_cur >= 0:
        has_f[m_cur] = 1
        if m_cur == 0 and t_cur < m0_min_t:
            m0_min_t = t_cur
        tid = tid_arr[m_cur]
        em_v = char_em[t_cur, m_cur]
        av_v = sl_adv[t_cur, tid]
        if em_v > max_em[m_cur]:
            max_em[m_cur] = em_v
        if av_v > max_av[m_cur]:
            max_av[m_cur] = av_v
        pm = bp[t_cur, m_cur]
        if pm == -1:
            break
        m_cur = pm
        t_cur -= 1

    t0_rel = m0_min_t if has_f[0] != 0 else int(s0[best_t1, M - 1])
    cnt = 0
    sum_em = 0.0
    sum_av = 0.0
    for m in range(M):
        if has_f[m] != 0:
            sum_em += float(max_em[m])
            sum_av += float(max_av[m])
            cnt += 1
    if cnt == 0:
        sc_m = -10.0
        p25_s = -10.0
        av_m = 0.0
    else:
        sc_m = sum_em / cnt
        av_m = sum_av / cnt
        vals = np.empty(cnt, dtype=np.float64)
        vi = 0
        for m in range(M):
            if has_f[m] != 0:
                vals[vi] = float(max_em[m])
                vi += 1
        p25_s = float(np.percentile(vals, 25.0))

    sc_bal = 0.5 * sc_m + 0.5 * p25_s
    dur_t = float((best_t1 + 1 - t0_rel) * frame_sec)
    dur_c = dur_t if dur_t >= 0.15 else 0.15
    q_m = sc_bal + 0.45 * av_m - 0.25 * abs(np.log(dur_c / dur_home))
    return True, q_m, t0_rel, best_t1, sc_m, p25_s, sc_bal, av_m


@_njit_cache
def _backtrack_ctc_bounds_nb(
    sl_em: np.ndarray,
    sl_adv: np.ndarray,
    has_fg: bool,
    sl_fg: np.ndarray,
    tid_arr: np.ndarray,
    max_m0_span: int,
    best_t1: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct per-character min/max relative frames for the winning channel."""
    W = sl_em.shape[0]
    M = tid_arr.shape[0]
    _, step_score, stay_score, _ = _run_ctc_dp_nb(sl_em, sl_adv, has_fg, sl_fg, tid_arr)

    dp = np.full((W, M), np.float32(-1e9), dtype=np.float32)
    bp = np.zeros((W, M), dtype=np.int32)
    s0 = np.zeros((W, M), dtype=np.int32)
    for t in range(W):
        dp[t, 0] = step_score[t, 0]
        s0[t, 0] = t

    for t in range(1, W):
        ext0 = dp[t - 1, 0] + stay_score[t, 0]
        fresh0 = step_score[t, 0]
        if ext0 >= fresh0 and (t - s0[t - 1, 0]) <= max_m0_span:
            dp[t, 0] = ext0
            bp[t, 0] = 0
            s0[t, 0] = s0[t - 1, 0]
        else:
            dp[t, 0] = fresh0
            bp[t, 0] = -1
            s0[t, 0] = t
        for m in range(1, M):
            c_stay = dp[t - 1, m] + stay_score[t, m]
            c_step = dp[t - 1, m - 1] + step_score[t, m]
            if c_step >= c_stay:
                dp[t, m] = c_step
                bp[t, m] = m - 1
            else:
                dp[t, m] = c_stay
                bp[t, m] = m

    ch_min = np.full(M, W, dtype=np.int32)
    ch_max = np.full(M, -1, dtype=np.int32)
    t_cur = best_t1
    m_cur = M - 1
    while t_cur >= 0 and m_cur >= 0:
        if t_cur < ch_min[m_cur]:
            ch_min[m_cur] = t_cur
        if t_cur > ch_max[m_cur]:
            ch_max[m_cur] = t_cur
        pm = bp[t_cur, m_cur]
        if pm == -1:
            break
        m_cur = pm
        t_cur -= 1
    return ch_min, ch_max


def _waveform_matches(src: np.ndarray, dst: np.ndarray, st: float, en: float, dt: float) -> bool:
    """用 16 kHz 原声核对候选时差。句首、中、尾须在同一耳道、同一采样偏移上吻合。"""
    sr = 16000
    start, stop = round(st * sr), round(en * sr)
    offset, pad = round(dt * sr), round(FRAME_SEC * sr)
    width = min(sr // 4, (stop - start) // 3)
    if (width < sr // 8 or start < 0 or stop > src.shape[1]
            or start + offset < pad or stop + offset + pad > dst.shape[1]):
        return False
    for x, y in zip(src, dst):
        scores = []
        for i in (start, (start + stop - width) // 2, stop - width):
            a = x[i:i + width].astype(np.float64)
            b = y[i + offset - pad:i + offset + width + pad].astype(np.float64)
            a -= a.mean()
            power = np.dot(a, a)
            if power < width * 1e-7:
                break
            energy = np.cumsum(np.pad(b * b, (1, 0)))
            norm = np.sqrt(power * np.maximum(energy[width:] - energy[:-width], width * 1e-9))
            scores.append(np.correlate(b, a) / norm)
        if len(scores) == 3:
            corr = np.array(scores)
            lag = int(corr.mean(axis=0).argmax())
            peak = corr[:, lag]
            if not (peak.min() >= .18 and peak.mean() >= .35 and np.all(peak >= .85 * corr.max(axis=1))):
                continue
            # 句尾窗前半相同、后半已被剪走时，整窗相关性仍可能偏高。
            tail = sr // 8
            end = stop + offset + lag - pad
            u = x[stop-tail:stop].astype(np.float64)
            v = y[end-tail:end].astype(np.float64)
            u -= u.mean()
            v -= v.mean()
            if np.dot(u, v) > .20 * np.sqrt(np.dot(u, u) * np.dot(v, v) + 1e-12):
                return True
    return False


def _held_vowel_span(
    wav: np.ndarray, emission: np.ndarray, vowel_id: int, st: float, en: float,
) -> Optional[Tuple[float, float]]:
    """短拖音常只在中段有 CTC 峰。要求持续的元音证据，并回溯到最近的静音边缘。"""
    frame = round(16000 * FRAME_SEC)
    start, stop = round(st / FRAME_SEC), round(en / FRAME_SEC)
    lo, hi = max(0, start - 35), min(len(emission), wav.shape[1] // frame, stop + 45)
    if start <= lo or stop <= start or stop >= hi:
        return None
    power = np.mean(wav[:, lo*frame:hi*frame].reshape(len(wav), -1, frame) ** 2, axis=(0, 2))
    level = float(np.median(power[start-lo:stop-lo]))
    if level < 1e-6:
        return None
    quiet = power[:start-lo] < level * .01
    edges = np.flatnonzero(quiet[:-2] & quiet[1:-1] & quiet[2:])
    if not len(edges):
        return None
    onset = lo + int(edges[-1]) + 3
    scores = emission[onset:hi, vowel_id]
    borders = np.flatnonzero(np.diff(np.r_[False, scores >= -6., False]))
    runs = [(a, b) for a, b in zip(borders[::2], borders[1::2]) if b - a >= 15]
    if len(runs) != 1:
        return None
    a, b = runs[0]
    if (a > 16 or onset + a > stop + 2 or onset + b < start or onset + b >= hi
            or scores[a:b].max() < -4.6 or b < 22):
        return None
    return onset * FRAME_SEC, (onset + int(b)) * FRAME_SEC


def _stereo_phone_path(
    channels: Sequence[np.ndarray], ids: Sequence[int], start: float, end: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """在叠声里寻找同一耳道上连续、唯一的音素峰。返回各音素的秒数和原始分数。

    另一人的发音会压低两峰之间的 blank 分数，因此只对有序峰打分，并限制相邻
    音素间隔。仅供已确认的双视角两句冲突使用，不能用来给普通台词全轨搜音。
    """
    if len(channels) != 3 or not 5 <= len(ids) <= 12 or not 0 < end - start <= 45.0:
        return None
    lo = max(0, int(np.ceil(start / FRAME_SEC)))
    hi = min(int(end / FRAME_SEC), len(channels[1]), len(channels[2]))
    if hi - lo < len(ids):
        return None
    # 允许拖音，但不能把距离很远的零散峰拼成一句。
    step_min, step_max = round(.04 / FRAME_SEC), round(.46 / FRAME_SEC)
    phones = np.arange(len(ids))
    matches = []
    for ear, other in ((1, 2), (2, 1)):
        raw = channels[ear][lo:hi, ids]
        contrast = raw - channels[other][lo:hi, ids]
        scores = raw + .2 * np.clip(contrast, -3., 3.)
        scores[~np.isfinite(scores) | (raw < -4.8)] = -np.inf
        dp = scores[:, 0]
        back = []
        for col in scores.T[1:]:
            prev = np.lib.stride_tricks.sliding_window_view(
                np.pad(dp, (step_max, 0), constant_values=-np.inf), step_max - step_min + 1
            )[:len(dp)]
            back.append(np.arange(len(dp)) - step_max + prev.argmax(axis=1))
            dp = prev.max(axis=1) + col
        for last in np.flatnonzero(np.isfinite(dp)):
            path = [last]
            for parent in reversed(back):
                path.append(parent[path[-1]])
            frames = np.array(path[::-1])
            peaks = raw[frames, phones]
            if (peaks.mean() < -2.6 or np.count_nonzero(peaks < -3.5) > 1
                    or np.count_nonzero(contrast[frames, phones] >= 2.) * 2 < len(ids)):
                continue
            times = (frames + lo) * FRAME_SEC
            matches.append((times, peaks))
    # 同一发音可有多个相邻的收尾帧，出现两个不同的读法位置则放弃。
    if not matches or np.max(np.ptp([t for t, _ in matches], axis=0)) > .20:
        return None
    return max(matches, key=lambda hit: hit[1].mean())


def slice_ctc_verify_clause(
    tokens: Sequence[str],
    ctx: Dict[str, Any],
    channels: Sequence[np.ndarray],
    phoneme_adv_np: np.ndarray,
    center_st_sec: float,
    center_en_sec: float,
    search_pad_sec: float,
    fg_occupied_mask: Optional[np.ndarray] = None,
    fg_char_mask: Optional[np.ndarray] = None,
    tid_seq: Optional[Sequence[int]] = None,
    build_tokens: bool = False,
) -> Dict[str, Any]:
    """在局部 Δt 搜索窗内跨 (coop, L, R) 三通道执行切片 CTC 对齐验证。"""
    if not tokens:
        return {"matched": False, "score": -10.0, "adv": 0.0, "fg_overlap": 1.0, "tokens": []}
    tok_dict = _get_tokenizer_dict(ctx)
    if tid_seq is None:
        tid_seq = [int(tok_dict[ch]) for t in tokens for ch in t if ch in tok_dict]
    if not tid_seq:
        return {"matched": False, "score": -10.0, "adv": 0.0, "fg_overlap": 1.0, "tokens": []}

    T_total = int(channels[0].shape[0])
    dur_home = max(0.25, center_en_sec - center_st_sec)
    win_st_f = max(0, int(round((center_st_sec - search_pad_sec) / FRAME_SEC)))
    win_en_f = min(T_total, int(round((center_en_sec + search_pad_sec) / FRAME_SEC)))
    W, M = win_en_f - win_st_f, len(tid_seq)
    if W < max(8, len(tokens) * 2, M + 2):
        return {"matched": False, "score": -10.0, "adv": 0.0, "fg_overlap": 1.0, "tokens": []}

    min_dur_f = max(4, int(round(min(0.35, dur_home * 0.45) / FRAME_SEC)))
    max_dur_f = max(min_dur_f + 6, int(round(max(dur_home * 1.85, dur_home + 1.2) / FRAME_SEC)))
    expected_mid_f = 0.5 * ((center_st_sec + center_en_sec) / FRAME_SEC) - win_st_f
    max_m0_span = int(round(dur_home * 1.65 / FRAME_SEC)) + 15
    tid_arr = np.asarray(tid_seq, dtype=np.int32)
    sl_adv = phoneme_adv_np[win_st_f:win_en_f]
    has_fg = fg_char_mask is not None
    sl_fg = fg_char_mask[win_st_f:win_en_f] if has_fg else _EMPTY_F2D

    best_out: Dict[str, Any] = {
        "matched": False, "score": -10.0, "p25_score": -10.0, "sc_bal": -10.0,
        "adv": 0.0, "dur_ratio": 1.0, "fg_overlap": 1.0, "tokens": [],
    }
    best_q = -99.0
    best_ch_sl = None
    best_t1_rel = -1

    for ch_np in channels:
        sl_em = ch_np[win_st_f:win_en_f]
        matched, q_m, t0_rel, best_t1, sc_m, p25_s, sc_bal, av_m = _eval_ctc_channel_nb(
            sl_em, sl_adv, has_fg, sl_fg, tid_arr,
            float(expected_mid_f), int(min_dur_f), int(max_dur_f), int(max_m0_span),
            float(dur_home), float(FRAME_SEC),
        )
        if not matched or q_m <= best_q:
            continue
        best_q = q_m
        best_ch_sl = sl_em
        best_t1_rel = int(best_t1)
        t0_abs = win_st_f + int(t0_rel)
        t1_abs = win_st_f + int(best_t1)
        dur_t = float((t1_abs + 1 - t0_abs) * FRAME_SEC)
        fg_ov = float(np.mean(fg_occupied_mask[t0_abs : t1_abs + 1])) if fg_occupied_mask is not None else 0.0
        best_out = {
            "matched": True, "score": float(sc_m), "p25_score": float(p25_s), "sc_bal": float(sc_bal),
            "adv": float(av_m), "dur_ratio": dur_t / dur_home, "fg_overlap": fg_ov,
            "start_sec": t0_abs * FRAME_SEC, "end_sec": (t1_abs + 1) * FRAME_SEC, "tokens": [],
        }

    if build_tokens and best_out["matched"] and best_ch_sl is not None:
        ch_min, ch_max = _backtrack_ctc_bounds_nb(best_ch_sl, sl_adv, has_fg, sl_fg, tid_arr, int(max_m0_span), best_t1_rel)
        t0_abs = int(round(best_out["start_sec"] / FRAME_SEC))
        t1_abs = int(round(best_out["end_sec"] / FRAME_SEC)) - 1
        sc_m = float(best_out["score"])
        tok_res: List[Dict[str, Any]] = []
        cur = 0
        for tok in tokens:
            k_len = sum(1 for c in tok if c in tok_dict)
            mn_f = W
            mx_f = -1
            for mj in range(cur, min(M, cur + k_len)):
                if ch_max[mj] >= ch_min[mj]:
                    if ch_min[mj] < mn_f:
                        mn_f = int(ch_min[mj])
                    if ch_max[mj] > mx_f:
                        mx_f = int(ch_max[mj])
            cur += max(0, k_len)
            st_s = (win_st_f + mn_f if mx_f >= mn_f else t0_abs) * FRAME_SEC
            en_s = ((win_st_f + mx_f if mx_f >= mn_f else t1_abs) + 1) * FRAME_SEC
            tok_res.append({
                "token": tok, "start": _format_time(st_s), "end": _format_time(en_s),
                "original_start": st_s, "original_end": en_s, "score": sc_m,
            })
        best_out["tokens"] = tok_res
    return best_out


# ══════════════════════════════════════════════════════════════════════════
#  1. 纯声学跨视角分段相似度对齐 (Clean Pure-Audio SimSeg)
# ══════════════════════════════════════════════════════════════════════════

def _extract_audio_feat(ctx: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    coop_em = build_cooperative_stereo_emission(ctx, ear_bias=0.0).detach().cpu().numpy()
    blank = int(ctx.get("blank", 0))
    ignored = set(ctx.get("ignored_classes", ()))
    valid_cls = [c for c in range(coop_em.shape[1]) if c != blank and c not in ignored]
    ph_logp = np.clip(coop_em[:, valid_cls], -7.5, 0.0).astype(np.float32)
    rms_max = np.clip(
        np.maximum(np.asarray(ctx["rms_l"], dtype=np.float32), np.asarray(ctx["rms_r"], dtype=np.float32)),
        -65.0,
        0.0,
    ).reshape(-1, 1)
    feat = np.concatenate([ph_logp, np.max(ph_logp, axis=1, keepdims=True), rms_max], axis=1)
    feat = (feat - np.mean(feat, axis=0, keepdims=True)) / (np.std(feat, axis=0, keepdims=True) + 1e-6)
    return feat.astype(np.float32), ph_logp


def _phoneme_cos_sim(ph_A: np.ndarray, ph_B: np.ndarray, st_A: int, st_B: int, win_f: int) -> float:
    sl_A, sl_B = ph_A[st_A : st_A + win_f], ph_B[st_B : st_B + win_f]
    if len(sl_A) == 0 or len(sl_A) != len(sl_B):
        return 0.0
    both = (np.max(sl_A, axis=1) > -3.2) & (np.max(sl_B, axis=1) > -3.2)
    if int(np.sum(both)) < 15:
        return 0.0
    pA = np.exp(sl_A[both] - np.max(sl_A[both], axis=1, keepdims=True))
    pB = np.exp(sl_B[both] - np.max(sl_B[both], axis=1, keepdims=True))
    pA /= np.sum(pA, axis=1, keepdims=True) + 1e-8
    pB /= np.sum(pB, axis=1, keepdims=True) + 1e-8
    return float(np.mean(np.sum(pA * pB, axis=1) / (np.linalg.norm(pA, axis=1) * np.linalg.norm(pB, axis=1) + 1e-8)))


def detect_clean_audio_segments(
    ctx_A: Dict[str, Any],
    ctx_B: Dict[str, Any],
    win_sec: float = 20.0,
    step_sec: float = 5.0,
) -> List[Dict[str, Any]]:
    """纯声学 A<->B 相似度分段：批处理 FFT 扫描与活跃音素余弦门槛 (ctc_sim >= 0.22)。"""
    feat_A, ph_A = _extract_audio_feat(ctx_A)
    feat_B, ph_B = _extract_audio_feat(ctx_B)
    T_A, D = feat_A.shape
    T_B = feat_B.shape[0]
    win_f = int(round(win_sec / FRAME_SEC))
    step_f = max(50, int(round(step_sec / FRAME_SEC)))
    if T_A < win_f or T_B < win_f:
        return []

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cs_A = np.concatenate([[0.0], np.cumsum(np.sum(feat_A.astype(np.float64) ** 2, axis=1))])
    n_valid_A = T_A - win_f + 1
    denom = np.sqrt(np.maximum(1e-6, cs_A[win_f:] - cs_A[:-win_f])[:n_valid_A] * float(D * win_f)).astype(np.float32)
    n_fft = 1 << int(np.ceil(np.log2(T_A + win_f + 1)))
    sep_f = int(round(1.5 / FRAME_SEC))

    feat_A_t = torch.from_numpy(feat_A).to(dev, dtype=torch.float32)
    F_A_t = torch.fft.rfft(feat_A_t, n=n_fft, dim=0)
    denom_t = torch.from_numpy(denom).to(dev, dtype=torch.float32)
    del feat_A_t

    win_starts_B = [
        st_B for st_B in range(0, T_B - win_f + 1, step_f)
        if float(np.std(feat_B[st_B : st_B + win_f])) >= 0.12
    ]

    hits: List[Dict[str, Any]] = []
    batch_sz = 16 if dev.type == "cuda" else 8
    with torch.no_grad():
        for b0 in range(0, len(win_starts_B), batch_sz):
            batch_sts = win_starts_B[b0 : b0 + batch_sz]
            segs = np.stack([feat_B[st_B : st_B + win_f] for st_B in batch_sts], axis=0)
            segs_n = (segs - np.mean(segs, axis=1, keepdims=True)) / (np.std(segs, axis=1, keepdims=True) + 1e-6)
            segs_t = torch.from_numpy(segs_n).to(dev, dtype=torch.float32)
            F_B_batch = torch.fft.rfft(segs_t, n=n_fft, dim=1)
            cross = torch.sum(F_A_t.unsqueeze(0) * torch.conj(F_B_batch), dim=2)
            ncc_batch = (torch.fft.irfft(cross, n=n_fft, dim=1)[:, :n_valid_A] / denom_t.unsqueeze(0)).detach().cpu().numpy()
            del segs_t, F_B_batch, cross

            for bi, st_B in enumerate(batch_sts):
                ncc = ncc_batch[bi]
                med, std = float(np.median(ncc)), float(np.std(ncc) + 1e-6)
                nw = ncc.copy()
                kept_w = 0
                for _ in range(8):
                    pk = int(np.argmax(nw))
                    pv = float(nw[pk])
                    z = (pv - med) / std
                    if z < 3.0 or pv < 0.045:
                        break
                    sim = _phoneme_cos_sim(ph_A, ph_B, pk, st_B, win_f)
                    if sim >= 0.22:
                        hits.append({
                            "st_B": st_B * FRAME_SEC, "en_B": (st_B + win_f) * FRAME_SEC,
                            "st_A": pk * FRAME_SEC, "en_A": (pk + win_f) * FRAME_SEC,
                            "dt_AB": float((pk - st_B) * FRAME_SEC), "w": float(z * sim),
                        })
                        kept_w += 1
                        if kept_w >= 3:
                            break
                    nw[max(0, pk - sep_f) : min(n_valid_A, pk + sep_f + 1)] = -1e9
    del F_A_t, denom_t

    hits.sort(key=lambda h: (h["st_B"], -h["w"]))
    clusters: List[Dict[str, Any]] = []
    for h in hits:
        best_cl, best_d = None, 1e9
        for cl in clusters:
            if abs(h["dt_AB"] - cl["dt_cur"]) <= 2.0 and (cl["last_st_B"] - 0.5) <= h["st_B"] <= (cl["last_en_B"] + 45.0):
                d = abs(h["dt_AB"] - cl["dt_cur"])
                if d < best_d:
                    best_d, best_cl = d, cl
        if best_cl is not None:
            best_cl["items"].append(h)
            best_cl["last_st_B"] = max(best_cl["last_st_B"], h["st_B"])
            best_cl["last_en_B"] = max(best_cl["last_en_B"], h["en_B"])
            best_cl["dt_cur"] = float(np.median([x["dt_AB"] for x in best_cl["items"][-4:]]))
        else:
            clusters.append({"items": [h], "last_st_B": h["st_B"], "last_en_B": h["en_B"], "dt_cur": h["dt_AB"]})

    sim_segs: List[Dict[str, Any]] = []
    for cl in clusters:
        its = cl["items"]
        tw = float(sum(x["w"] for x in its))
        if (len(its) >= 3 and tw >= 18.0) or tw >= 25.0:
            sim_segs.append({
                "A_st": min(x["st_A"] for x in its), "A_en": max(x["en_A"] for x in its),
                "B_st": min(x["st_B"] for x in its), "B_en": max(x["en_B"] for x in its),
                "dt_AB": float(np.median([x["dt_AB"] for x in its])),
                "weight": tw, "count": len(its),
            })
    if not sim_segs:
        return []
    return _viterbi_refine_sim_segs(feat_A, ph_A, feat_B, ph_B, sim_segs)


def _viterbi_refine_sim_segs(
    feat_A: np.ndarray,
    ph_A: np.ndarray,
    feat_B: np.ndarray,
    ph_B: np.ndarray,
    raw_segs: Sequence[Dict[str, Any]],
    bin_sec: float = 1.0,
    switch_pen: float = 1.2,
    base_thr: float = 0.045,
) -> List[Dict[str, Any]]:
    """用零均值特征相关 + 1D Viterbi 将 FFT 候选偏移解析为 B 轴严格互斥、精确切点的同步段。

    - 未同步/错误偏移的零均值特征相关期望严格为 0.00，天然隔离不同步区间（UNSYNCED=0）；
    - 双轨均静音的 4s 窗发射差为 0（中性），不会在正常停顿处把同步段切碎；
    - 每个 B 轴时刻至多归属 1 个唯一的 dt_AB，彻底消除重叠 SimSeg 与 650s 盲目外推。
    """
    sorted_s = sorted(raw_segs, key=lambda s: -float(s.get("weight", 1.0)))
    cand_dts: List[float] = []
    for s in sorted_s:
        dt = float(s["dt_AB"])
        if not any(abs(dt - c) <= 1.2 for c in cand_dts):
            cand_dts.append(dt)
    if not cand_dts:
        return []
    cand_dts.sort()
    K = len(cand_dts)

    T_A = int(feat_A.shape[0])
    T_B = int(feat_B.shape[0])
    act_A = np.max(ph_A, axis=1) > -3.5
    act_B = np.max(ph_B, axis=1) > -3.5
    bin_f = max(1, int(round(bin_sec / FRAME_SEC)))
    win_f = max(bin_f, int(round(4.0 / FRAME_SEC)))
    n_bins = max(1, T_B // bin_f)

    # E[g, 0] = 0.0 (UNSYNCED), E[g, k+1] = local zero-mean correlation - base_thr
    # 先对每个 lag 独立算 4s 窗均值再跨 lag 取 max，彻底消除逐帧 max 的正偏置 (E[max]>0)
    E = np.zeros((n_bins, K + 1), dtype=np.float64)
    for k, dt in enumerate(cand_dts):
        sh_f = int(round(dt / FRAME_SEC))
        lag_cs: List[np.ndarray] = []
        for lag in (-1, 0, 1):
            off = sh_f + lag
            c_arr = np.zeros(T_B, dtype=np.float64)
            b0 = max(0, -off)
            b1 = min(T_B, T_A - off)
            if b1 > b0:
                c_arr[b0:b1] = np.mean(feat_A[b0 + off : b1 + off] * feat_B[b0:b1], axis=1)
            lag_cs.append(np.concatenate([[0.0], np.cumsum(c_arr)]))

        for g in range(n_bins):
            b_mid = g * bin_f + bin_f // 2
            a_mid = b_mid + sh_f
            if a_mid < 0 or a_mid >= T_A:
                E[g, k + 1] = -1e6
                continue
            f0 = max(0, b_mid - win_f // 2)
            f1 = min(T_B, f0 + win_f)
            a0 = max(0, f0 + sh_f)
            a1 = min(T_A, f1 + sh_f)
            if f1 - f0 < 25 or a1 - a0 < 25:
                E[g, k + 1] = -1e6
                continue
            n_act = int(np.sum(act_B[f0:f1])) + int(np.sum(act_A[a0:a1]))
            if n_act < 10:
                E[g, k + 1] = 0.0
            else:
                inv_len = 1.0 / float(f1 - f0)
                c_val = max((cs[f1] - cs[f0]) * inv_len for cs in lag_cs)
                E[g, k + 1] = c_val - base_thr

    dp = np.full((n_bins, K + 1), -1e12, dtype=np.float64)
    bp = np.zeros((n_bins, K + 1), dtype=np.int32)
    dp[0] = E[0]
    for g in range(1, n_bins):
        prev = dp[g - 1]
        best_any_idx = int(np.argmax(prev))
        best_any_val = float(prev[best_any_idx]) - switch_pen
        # Second-best state for O(K) exact transition
        if K >= 1:
            tmp = prev.copy()
            tmp[best_any_idx] = -1e18
            second_idx = int(np.argmax(tmp))
            second_val = float(prev[second_idx]) - switch_pen
        else:
            second_idx, second_val = 0, -1e18
        for s in range(K + 1):
            stay_v = float(prev[s])
            sw_idx = second_idx if s == best_any_idx else best_any_idx
            sw_val = second_val if s == best_any_idx else best_any_val
            if stay_v >= sw_val:
                dp[g, s] = stay_v + E[g, s]
                bp[g, s] = s
            else:
                dp[g, s] = sw_val + E[g, s]
                bp[g, s] = sw_idx

    path = np.zeros(n_bins, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for g in range(n_bins - 2, -1, -1):
        path[g] = bp[g + 1, path[g + 1]]

    dur_A = float(T_A * FRAME_SEC)
    dur_B = float(T_B * FRAME_SEC)
    refined: List[Dict[str, Any]] = []
    g = 0
    while g < n_bins:
        st_s = int(path[g])
        if st_s == 0:
            g += 1
            continue
        g0 = g
        while g < n_bins and int(path[g]) == st_s:
            g += 1
        g1 = g
        dt = cand_dts[st_s - 1]
        seg_e = float(np.sum(E[g0:g1, st_s]))
        if (g1 - g0) >= 6 and seg_e > 1.0:
            b_st = float(g0 * bin_sec)
            b_en = min(dur_B, float(g1 * bin_sec))
            a_st = max(0.0, b_st + dt)
            a_en = min(dur_A, b_en + dt)
            if a_en > a_st + 2.0 and b_en > b_st + 2.0:
                refined.append({
                    "A_st": a_st, "A_en": a_en,
                    "B_st": b_st, "B_en": b_en,
                    "dt_AB": dt, "weight": seg_e, "count": int(g1 - g0),
                })

    if not refined:
        # 极端短轨回退：保留原始 FFT 聚类结果避免空退化
        out_fb = list(raw_segs)
        out_fb.sort(key=lambda s: (s["A_st"], s["B_st"]))
        return out_fb

    refined.sort(key=lambda s: (s["A_st"], s["B_st"]))
    return refined




def ensure_numba_warmed_up(n_classes: int) -> None:
    """预热本地 Numba 核（确保多线程并发前已完成首次 JIT 加载，避免编译锁竞争）。"""
    global _NUMBA_WARMED_UP
    if _HAS_NUMBA and not _NUMBA_WARMED_UP:
        _dummy_em = np.zeros((10, max(4, int(n_classes))), dtype=np.float32)
        _dummy_tid = np.array([1, 2], dtype=np.int32)
        _eval_ctc_channel_nb(_dummy_em, _dummy_em, False, _EMPTY_F2D, _dummy_tid, 5.0, 2, 8, 8, 0.25, float(FRAME_SEC))
        _backtrack_ctc_bounds_nb(_dummy_em, _dummy_em, False, _EMPTY_F2D, _dummy_tid, 8, 5)
        _NUMBA_WARMED_UP = True
