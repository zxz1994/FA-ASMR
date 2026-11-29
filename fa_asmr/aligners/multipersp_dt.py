# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 每角色零串音双模板 2D 匹配滤波 Δt_spk(t) 求解与局部偏移曲线提取。

纯第一性原理信号处理与统计可辨识性架构：
  1. 双模板构建（H_hyb + H_1hot）：
     - 独白帧：0.55 * 双中心化源声学特征 + 0.45 * 类中心化脚本音素模板（消除元音直流偏置）；
     - 叠声帧：1.00 * 类中心化脚本音素模板（物理上 100% 免疫跨角色声学串音）；
     - 独立保留纯 H_1hot 模板用于全段相干校验，彻底杜绝另一角色强信号串入。
  2. 说话人专属目标前景掩蔽（fg_other_tgt）：
     - 仅衰减目标轨上【其他角色】的近麦实词帧，绝不衰减本角色的 SHARED 语音。
  3. 精确局部方差归一化 25s 滑窗 FFT Z-map + Q99 上尾校准 + 静音断开 1D-Kadane 核心裁切
     + 双模板全段相干校验（Z_hyb >= 5.5, m_hyb >= 0.45 且 H_1hot 同滞后确认）。
  4. 单说话人目标时间轴严格包含不变量（Strict Bijective Target-Timeline Subsumption）：
     - 若同角色一弱段的目标区间 >= 95% 严格落入更强段（z_strong >= z_weak + 2.0）内部且无独立外延，
       剔除该物理不可能的重复目标伪段。
  5. 零额外 FFT 提取每段平滑局部 dt_curve(t)，供 Step 4 窄容差（±60ms）精确整句匹配滤波复用。
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from fa_asmr.aligners.align_acoustic import FRAME_SEC
from fa_asmr.aligners.multispeaker_acoustic import _clause_summary

_FFT_LOCK = threading.Lock()


def doubly_center_emission(
    em_raw: np.ndarray,
    valid_cls: Sequence[int],
    clip_lo: float = -20.0,
    fg_mask: Optional[np.ndarray] = None,
    fg_weight: float = 0.15,
) -> np.ndarray:
    """对有效音素类的对数发射概率矩阵执行行/列双中心化，并按需对其他角色前景帧降权。"""
    X = np.maximum(em_raw[:, valid_cls].astype(np.float32), np.float32(clip_lo))
    X -= np.mean(X, axis=1, keepdims=True)
    if fg_mask is not None:
        w = np.where(fg_mask > 0.5, np.float32(fg_weight), np.float32(1.0))
        keep = fg_mask <= 0.5
        mu = (
            np.mean(X[keep], axis=0, keepdims=True)
            if int(np.sum(keep)) >= 50
            else np.mean(X, axis=0, keepdims=True)
        )
        X = (X - mu) * w[:, None]
    else:
        X -= np.mean(X, axis=0, keepdims=True)
    X -= np.mean(X, axis=1, keepdims=True)
    return X


def build_other_speaker_fg_mask(
    probe_side: Dict[str, Dict[int, List[Dict[str, Any]]]],
    spk_to_clauses: Dict[str, List[int]],
    exclude_spk: str,
    T_len: int,
    excl_clauses: Optional[Sequence[int]] = None,
    score_thr: float = -3.0,
) -> np.ndarray:
    """构造仅覆盖【其他角色】清晰语音帧的二值掩码（绝不遮蔽 exclude_spk 自身）。"""
    fg = np.zeros(T_len, dtype=np.float32)
    excl_set = set(excl_clauses or ())
    for ospk, ocl in spk_to_clauses.items():
        if ospk == exclude_spk:
            continue
        pr = probe_side.get(ospk, {})
        for ci in ocl:
            if ci in excl_set:
                continue
            inf = _clause_summary(pr.get(ci, []))
            if not inf["skipped"] and float(inf["score"]) >= score_thr:
                f0 = max(0, int(round(float(inf["st"]) / FRAME_SEC)) - 2)
                f1 = min(T_len, int(round(float(inf["en"]) / FRAME_SEC)) + 3)
                if f1 > f0:
                    fg[f0:f1] = 1.0
    return fg


def build_dual_speaker_templates(
    coop_src: np.ndarray,
    probe_src_all: Dict[str, Dict[int, List[Dict[str, Any]]]],
    spk_to_clauses: Dict[str, List[int]],
    spk: str,
    tok_dict: Dict[str, int],
    ono_flags: Sequence[int],
    valid_cls: Sequence[int],
    excl_src: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为单一说话人 spk 一次性构建 (H_hyb, H_1hot, act_spk) 零串音双模板。"""
    T_h = int(coop_src.shape[0])
    V = len(valid_cls)
    cls_to_v = {int(c): i for i, c in enumerate(valid_cls)}
    H1 = np.zeros((T_h, V), dtype=np.float32)
    act_spk = np.zeros(T_h, dtype=np.float32)
    w_frame = np.zeros(T_h, dtype=np.float32)
    excl_set = set(excl_src or ())

    act_oth = build_other_speaker_fg_mask(
        probe_src_all, spk_to_clauses, exclude_spk=spk, T_len=T_h,
        excl_clauses=excl_set, score_thr=-3.8,
    )
    pr_spk = probe_src_all.get(spk, {})

    for ci in spk_to_clauses.get(spk, ()):
        if ci in excl_set:
            continue
        w_cl = 0.65 if (ci < len(ono_flags) and ono_flags[ci] != 0) else 1.0
        items = pr_spk.get(ci)
        if not items:
            continue
        inf = _clause_summary(items)
        if inf["skipped"] or float(inf["dur"]) < 0.06:
            continue
        for r in items:
            if r.get("skipped") or r.get("original_start") is None or r.get("original_end") is None:
                continue
            tok = str(r.get("token", ""))
            v_ids = [
                cls_to_v[int(tok_dict[ch])]
                for ch in tok
                if ch in tok_dict and int(tok_dict[ch]) in cls_to_v
            ]
            if not v_ids:
                continue
            u_vids = sorted(set(v_ids))
            c_ids = [int(valid_cls[v]) for v in u_vids]
            f0 = max(0, min(T_h - 1, int(round(float(r["original_start"]) / FRAME_SEC))))
            f1 = max(f0 + 1, min(T_h, int(round(float(r["original_end"]) / FRAME_SEC))))
            sl = coop_src[f0:f1, :][:, c_ids].astype(np.float32)
            mx = np.max(sl, axis=1, keepdims=True)
            ok_f = mx[:, 0] >= -5.0
            if not np.any(ok_f):
                continue
            ex = np.exp(sl - mx)
            probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-8)
            for lf in range(f1 - f0):
                if ok_f[lf]:
                    ff = f0 + lf
                    for jv, vi in enumerate(u_vids):
                        val = float(probs[lf, jv])
                        if val > H1[ff, vi]:
                            H1[ff, vi] = val
                    act_spk[ff] = 1.0
                    if w_cl > w_frame[ff]:
                        w_frame[ff] = w_cl

    m_act = act_spk > 0.5
    H1_unit = np.zeros_like(H1)
    if np.any(m_act):
        H1_unit[m_act] = H1[m_act] - np.mean(H1[m_act], axis=1, keepdims=True)
        H1_unit[m_act] /= np.linalg.norm(H1_unit[m_act], axis=1, keepdims=True) + 1e-6

    E_src = doubly_center_emission(coop_src, valid_cls, -20.0, None, 1.0)
    m_solo = m_act & (act_oth < 0.5)
    H_c = np.zeros_like(H1)
    if np.any(m_solo):
        H_c[m_solo] = E_src[m_solo] / (np.linalg.norm(E_src[m_solo], axis=1, keepdims=True) + 1e-6)

    H_hyb = np.where((act_oth < 0.5)[:, None], 0.55 * H_c + 0.45 * H1_unit, H1_unit)
    H_1hot = H1_unit.copy()
    if np.any(m_act):
        H_hyb[m_act] /= np.linalg.norm(H_hyb[m_act], axis=1, keepdims=True) + 1e-6
        H_hyb[m_act] *= w_frame[m_act, None]
        H_1hot[m_act] *= w_frame[m_act, None]

    # 3 帧 [0.25, 0.50, 0.25] 温和时序平滑，容忍 ±20ms 相位抖动
    if T_h >= 3:
        sm_h = 0.50 * H_hyb
        sm_h[1:] += 0.25 * H_hyb[:-1]
        sm_h[:-1] += 0.25 * H_hyb[1:]
        H_hyb = sm_h

        sm_1 = 0.50 * H_1hot
        sm_1[1:] += 0.25 * H_1hot[:-1]
        sm_1[:-1] += 0.25 * H_1hot[1:]
        H_1hot = sm_1

    return H_hyb, H_1hot, act_spk


def compute_exact_local_zmap(
    H_spk: np.ndarray,
    active_h: np.ndarray,
    tgt_chs: Sequence[np.ndarray],
    win_sec: float = 25.0,
    step_sec: float = 5.0,
    min_active_sec: float = 0.50,
    device: Optional[torch.device] = None,
) -> Tuple[List[int], np.ndarray, int]:
    """25s 滑窗精确局部方差归一化 FFT 匹配滤波，经 Q99 右尾校准输出 Z_map[n_w, n_valid_t]。"""
    T_h = int(H_spk.shape[0])
    T_t = int(tgt_chs[0].shape[0])
    win_f = int(round(win_sec / FRAME_SEC))
    step_f = max(50, int(round(step_sec / FRAME_SEC)))
    min_act_f = float(min_active_sec / FRAME_SEC)
    if T_h < win_f or T_t < win_f:
        return [], np.empty((0, 0), dtype=np.float32), win_f

    win_starts = [
        s for s in range(0, T_h - win_f + 1, step_f)
        if float(np.sum(active_h[s : s + win_f])) >= min_act_f
    ]
    nz = np.nonzero(active_h > 0.5)[0]
    if len(nz) > 0:
        tail_s = max(0, min(T_h - win_f, int(nz[-1]) - win_f + 25))
        if (
            (not win_starts or abs(tail_s - win_starts[-1]) >= step_f // 2)
            and float(np.sum(active_h[tail_s : tail_s + win_f])) >= min_act_f
        ):
            # The window anchored to the last voiced frame can precede later grid windows.
            win_starts = sorted(set(win_starts) | {tail_s})
    if not win_starts:
        return [], np.empty((0, 0), dtype=np.float32), win_f

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_valid_t = T_t - win_f + 1
    n_fft = 1 << int(np.ceil(np.log2(T_t + win_f + 1)))
    n_w = len(win_starts)
    Z_out = np.full((n_w, n_valid_t), -1e9, dtype=np.float32)
    batch_sz = 24 if dev.type == "cuda" else 8

    with _FFT_LOCK, torch.no_grad():
        F_tgts = [torch.fft.rfft(torch.from_numpy(ch).to(dev, dtype=torch.float32), n=n_fft, dim=0) for ch in tgt_chs]
        F_tgt_e = [
            torch.fft.rfft(torch.from_numpy(np.sum(ch**2, axis=1).astype(np.float32)).to(dev), n=n_fft, dim=0)
            for ch in tgt_chs
        ]
        for b0 in range(0, n_w, batch_sz):
            bst = win_starts[b0 : b0 + batch_sz]
            h_seg = np.stack([H_spk[s : s + win_f] for s in bst], axis=0)
            h_e = np.sum(h_seg**2, axis=2).astype(np.float32)
            F_h = torch.fft.rfft(torch.from_numpy(h_seg).to(dev, dtype=torch.float32), n=n_fft, dim=1)
            F_he = torch.fft.rfft(torch.from_numpy(h_e).to(dev, dtype=torch.float32), n=n_fft, dim=1)

            z_batch_max = torch.full((len(bst), n_valid_t), -1e9, device=dev, dtype=torch.float32)
            for F_t, F_te in zip(F_tgts, F_tgt_e):
                sc = torch.fft.irfft(torch.sum(F_t.unsqueeze(0) * torch.conj(F_h), dim=2), n=n_fft, dim=1)[:, :n_valid_t]
                loc_e = torch.fft.irfft(F_te.unsqueeze(0) * torch.conj(F_he), n=n_fft, dim=1)[:, :n_valid_t]
                med_e = torch.median(loc_e, dim=1, keepdim=True).values
                floor_e = torch.clamp(med_e * 0.25, min=1.0)
                norm_sc = sc / torch.sqrt(torch.clamp(loc_e, min=floor_e))
                med = torch.median(norm_sc, dim=1, keepdim=True).values
                mad = torch.median(torch.abs(norm_sc - med), dim=1, keepdim=True).values * 1.4826 + 1e-6
                z_ch = (norm_sc - med) / mad
                z_batch_max = torch.maximum(z_batch_max, z_ch)
                del sc, loc_e, norm_sc

            q50 = torch.median(z_batch_max, dim=1, keepdim=True).values
            q99 = torch.quantile(z_batch_max, 0.99, dim=1, keepdim=True)
            sig_up = torch.clamp((q99 - q50) / 2.3263478, min=0.25)
            Z_out[b0 : b0 + len(bst)] = ((z_batch_max - q50) / sig_up).detach().cpu().numpy()
            del F_h, F_he, z_batch_max
        del F_tgts, F_tgt_e
    return win_starts, Z_out, win_f


def coherent_segment_verify(
    H_spk: np.ndarray,
    active_h: np.ndarray,
    F_tgts: Sequence[torch.Tensor],
    F_tgt_e: Sequence[torch.Tensor],
    T_t: int,
    n_fft: int,
    f_st: int,
    f_en: int,
    dt_approx: float,
    search_rad_sec: float = 0.60,
    excl_rad_sec: float = 1.50,
) -> Tuple[float, float, float, float]:
    """全段单次相干 FFT 匹配滤波，返回 (dt_exact, z_coh_peak, z_wrong_max, margin)。"""
    L = f_en - f_st
    if L <= 25 or L > T_t or float(np.sum(active_h[f_st:f_en])) < 20.0:
        return dt_approx, 0.0, 99.0, -99.0

    n_valid = T_t - L + 1
    if n_valid < 20:
        return dt_approx, 0.0, 99.0, -99.0

    dev = F_tgts[0].device
    h_seg = H_spk[f_st:f_en]
    h_e = np.sum(h_seg**2, axis=1).astype(np.float32)

    with torch.no_grad():
        F_h = torch.fft.rfft(torch.from_numpy(h_seg).to(dev, dtype=torch.float32), n=n_fft, dim=0)
        F_he = torch.fft.rfft(torch.from_numpy(h_e).to(dev, dtype=torch.float32), n=n_fft, dim=0)
        z_max = torch.full((n_valid,), -1e9, device=dev, dtype=torch.float32)
        for F_t, F_te in zip(F_tgts, F_tgt_e):
            sc = torch.fft.irfft(torch.sum(F_t * torch.conj(F_h), dim=1), n=n_fft)[:n_valid]
            loc_e = torch.fft.irfft(F_te * torch.conj(F_he), n=n_fft)[:n_valid]
            med_e = torch.median(loc_e)
            floor_e = torch.clamp(med_e * 0.25, min=1.0)
            norm_sc = sc / torch.sqrt(torch.clamp(loc_e, min=floor_e))
            med = torch.median(norm_sc)
            mad = torch.median(torch.abs(norm_sc - med)) * 1.4826 + 1e-6
            z_ch = (norm_sc - med) / mad
            z_max = torch.maximum(z_max, z_ch)
        q50 = torch.median(z_max)
        q99 = torch.quantile(z_max, 0.99)
        sig_up = torch.clamp((q99 - q50) / 2.3263478, min=0.25)
        z_std = ((z_max - q50) / sig_up).detach().cpu().numpy()

    c_est = int(round(f_st + dt_approx / FRAME_SEC))
    rad_f = int(round(search_rad_sec / FRAME_SEC))
    lo = max(0, c_est - rad_f)
    hi = min(n_valid, c_est + rad_f + 1)
    if hi <= lo:
        return dt_approx, 0.0, 99.0, -99.0
    lp = int(np.argmax(z_std[lo:hi]))
    pk_idx = lo + lp
    z_peak = float(z_std[pk_idx])
    dt_exact = float((pk_idx - f_st) * FRAME_SEC)

    ex_f = int(round(excl_rad_sec / FRAME_SEC))
    z_wrong = z_std.copy()
    z_wrong[max(0, pk_idx - ex_f) : min(n_valid, pk_idx + ex_f + 1)] = -1e9
    z_wmax = float(np.max(z_wrong)) if len(z_wrong) > 0 else 0.0
    return dt_exact, z_peak, z_wmax, z_peak - z_wmax


def dual_template_verify_strict(
    H_hyb: np.ndarray,
    H_1hot: np.ndarray,
    active_h: np.ndarray,
    F_tgts: Sequence[torch.Tensor],
    F_tgt_e: Sequence[torch.Tensor],
    T_t: int,
    n_fft: int,
    f_st: int,
    f_en: int,
    dt_approx: float,
) -> Tuple[bool, float, float, float, float, float]:
    """严格双模板全段相干可辨识性准则（同时消灭跨角色串音与随机噪声假峰）。"""
    dt_h, z_h, _w_h, m_h = coherent_segment_verify(
        H_hyb, active_h, F_tgts, F_tgt_e, T_t, n_fft, f_st, f_en, dt_approx,
    )
    if z_h < 5.5 or m_h < 0.45:
        return False, dt_h, z_h, m_h, 0.0, -9.0

    dt_1, z_1, _w_1, m_1 = coherent_segment_verify(
        H_1hot, active_h, F_tgts, F_tgt_e, T_t, n_fft, f_st, f_en, dt_h, search_rad_sec=0.30,
    )
    same_lag = abs(dt_h - dt_1) <= 0.15
    ok = same_lag and ((z_1 >= 3.5 and m_1 >= -0.10) or (z_1 >= 5.0))
    return ok, dt_h, z_h, m_h, z_1, m_1


def trim_core_kadane(
    win_starts: Sequence[int],
    Z_map: np.ndarray,
    w0: int,
    w1: int,
    dt_approx: float,
    win_f: int = 1250,
    base: float = 2.6,
) -> Tuple[int, int]:
    """在未池化的 Z_map 上做静音断开的 1D-Kadane 核心提取，避免空档稀释真实信号。"""
    n_valid_t = int(Z_map.shape[1])
    rad_f = 15  # ±0.30s
    zs: List[float] = []
    for wi in range(w0, w1 + 1):
        c = int(round(win_starts[wi] + dt_approx / FRAME_SEC))
        lo = max(0, c - rad_f)
        hi = min(n_valid_t, c + rad_f + 1)
        zs.append(float(np.max(Z_map[wi, lo:hi])) if hi > lo else -5.0)
    if not zs:
        return w0, w1
    best_sc = -1e9
    best_a, best_b = 0, len(zs) - 1
    cur_sc = 0.0
    cur_a = 0
    for i, z in enumerate(zs):
        gap_break = i > 0 and (win_starts[w0 + i] - win_starts[w0 + i - 1]) > win_f
        v = min(10.0, z) - base
        if cur_sc <= 0.0 or gap_break:
            cur_sc = v
            cur_a = i
        else:
            cur_sc += v
        if cur_sc > best_sc:
            best_sc = cur_sc
            best_a, best_b = cur_a, i
    return w0 + best_a, w0 + best_b


def filter_subsumed_target_segments(
    segs: Sequence[Dict[str, Any]],
    min_contain_frac: float = 0.95,
    min_z_margin: float = 2.0,
) -> List[Dict[str, Any]]:
    """单说话人双射目标时间轴覆盖不变量：剔除目标区间 >= 95% 被同角色更强段严格吞没的伪段。"""
    kept: List[Dict[str, Any]] = []
    for i, si in enumerate(segs):
        ti0 = float(si["src_st"]) + float(si["dt"])
        ti1 = float(si["src_en"]) + float(si["dt"])
        li = max(1.0, ti1 - ti0)
        subsumed = False
        for j, sj in enumerate(segs):
            if i == j or abs(float(si["dt"]) - float(sj["dt"])) <= 3.0:
                continue
            if float(sj.get("z_coh", 0.0)) < float(si.get("z_coh", 0.0)) + min_z_margin:
                continue
            tj0 = float(sj["src_st"]) + float(sj["dt"])
            tj1 = float(sj["src_en"]) + float(sj["dt"])
            ov = max(0.0, min(ti1, tj1) - max(ti0, tj0))
            if (ov / li) >= min_contain_frac:
                subsumed = True
                break
        if not subsumed:
            kept.append(dict(si))
    return kept


def attach_local_dt_curves(
    segs: Sequence[Dict[str, Any]],
    win_starts: Sequence[int],
    Z_map: np.ndarray,
    win_f: int,
    max_drift_sec: float = 0.65,
    min_peak_z: float = 3.2,
) -> List[Dict[str, Any]]:
    """直接从 Stage 2 已算好的未池化 Z_map 中提取平滑分段线性局部偏移曲线 dt_curve（零额外 FFT）。"""
    n_valid_t = int(Z_map.shape[1]) if Z_map.ndim == 2 else 0
    rad_f = int(round(max_drift_sec / FRAME_SEC))
    out: List[Dict[str, Any]] = []
    for sg in segs:
        sg2 = dict(sg)
        dt0 = float(sg["dt"])
        pts_t: List[float] = []
        pts_dt: List[float] = []
        if n_valid_t > 0:
            for wi, st_f in enumerate(win_starts):
                t_mid = (st_f + 0.5 * win_f) * FRAME_SEC
                if not (float(sg["src_st"]) - 5.0 <= t_mid <= float(sg["src_en"]) + 5.0):
                    continue
                c = int(round(st_f + dt0 / FRAME_SEC))
                lo = max(0, c - rad_f)
                hi = min(n_valid_t, c + rad_f + 1)
                if hi <= lo:
                    continue
                sub = Z_map[wi, lo:hi]
                lp = int(np.argmax(sub))
                if float(sub[lp]) >= min_peak_z:
                    dt_w = float((lo + lp - st_f) * FRAME_SEC)
                    pts_t.append(t_mid)
                    pts_dt.append(dt_w)
        if len(pts_dt) >= 3:
            pts_dt = (
                [pts_dt[0]]
                + [float(np.median(pts_dt[i - 1 : i + 2])) for i in range(1, len(pts_dt) - 1)]
                + [pts_dt[-1]]
            )
        sg2["dt_curve"] = list(zip(pts_t, pts_dt))
        out.append(sg2)
    return out


def eval_dt_curve(seg: Dict[str, Any], t_src: float) -> float:
    """在源视角时刻 t_src 处求值段内平滑局部 Δt(t)。"""
    curve = seg.get("dt_curve")
    if not curve:
        return float(seg["dt"])
    if len(curve) == 1:
        return float(curve[0][1])
    ts = [p[0] for p in curve]
    ds = [p[1] for p in curve]
    return float(np.interp(t_src, ts, ds))


def solve_per_speaker_dt(
    H_hyb: np.ndarray,
    H_1hot: np.ndarray,
    active_h: np.ndarray,
    tgt_chs: Sequence[np.ndarray],
    win_sec: float = 25.0,
    step_sec: float = 5.0,
    min_active_sec: float = 0.50,
    dt_bin_sec: float = 0.10,
    kadane_base: float = 1.6,
    viterbi_base: float = 2.1,
    switch_dt_pen: float = 6.5,
    enter_exit_pen: float = 3.5,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """每角色 2D 匹配滤波 Δt_spk(t) 主求解器：返回经双模板校验、目标包含剔除并附带 dt_curve 的段列表。"""
    T_h = int(H_hyb.shape[0])
    T_t = int(tgt_chs[0].shape[0])
    win_f = int(round(win_sec / FRAME_SEC))
    if T_h < win_f or T_t < win_f:
        return []

    win_starts, Z_map, win_f = compute_exact_local_zmap(
        H_hyb, active_h, tgt_chs, win_sec=win_sec, step_sec=step_sec,
        min_active_sec=min_active_sec, device=device,
    )
    n_w, n_valid_t = Z_map.shape
    if n_w == 0 or n_valid_t == 0:
        return []

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_fft_full = 1 << int(np.ceil(np.log2(T_t + T_h + 1)))

    bin_f = max(1, int(round(dt_bin_sec / FRAME_SEC)))
    pad_len = (bin_f - (n_valid_t % bin_f)) % bin_f
    Z_pad = np.pad(Z_map, ((0, 0), (0, pad_len)), constant_values=-1e9) if pad_len else Z_map
    n_cb = Z_pad.shape[1] // bin_f
    Z_blk = Z_pad.reshape(n_w, n_cb, bin_f).max(axis=2)
    Z_blk_sm = (
        np.maximum(Z_blk, np.pad(Z_blk[:, 1:], ((0, 0), (0, 1)), constant_values=-1e9))
        if n_cb >= 2
        else Z_blk
    )
    for wi in range(n_w):
        row = Z_blk_sm[wi]
        q50, q99 = np.percentile(row, [50.0, 99.0])
        Z_blk_sm[wi] = (row - float(q50)) / max(0.25, float(q99 - q50) / 2.3263478)

    b_min = int(np.floor((0 - max(win_starts)) / bin_f)) - 1
    b_max = int(np.ceil((n_valid_t - min(win_starts)) / bin_f)) + 1
    n_dt = b_max - b_min + 1
    M = np.full((n_w, n_dt), -10.0, dtype=np.float32)
    valid_M = np.zeros((n_w, n_dt), dtype=bool)
    for wi, st_f in enumerate(win_starts):
        sh_b = int(round(st_f / bin_f))
        dst0 = -sh_b - b_min
        dst1 = dst0 + n_cb
        src0 = max(0, -dst0)
        src1 = min(n_cb, n_dt - dst0)
        d0 = max(0, dst0)
        d1 = d0 + (src1 - src0)
        if d1 > d0:
            M[wi, d0:d1] = Z_blk_sm[wi, src0:src1]
            valid_M[wi, d0:d1] = True

    val = np.where(valid_M, np.minimum(10.0, M) - np.float32(kadane_base), np.float32(-kadane_base))
    cur = np.zeros(n_dt, dtype=np.float32)
    cur_st = np.zeros(n_dt, dtype=np.int32)
    best = np.zeros(n_dt, dtype=np.float32)
    best_st = np.zeros(n_dt, dtype=np.int32)
    best_en = np.zeros(n_dt, dtype=np.int32)
    for wi in range(n_w):
        gap_break = wi > 0 and (win_starts[wi] - win_starts[wi - 1]) > win_f * 2
        reset = np.ones(n_dt, dtype=bool) if gap_break else (cur <= 0.0)
        cur = np.where(reset, val[wi], cur + val[wi])
        cur_st = np.where(reset, wi, cur_st)
        upd = cur > best
        best = np.where(upd, cur, best)
        best_st = np.where(upd, cur_st, best_st)
        best_en = np.where(upd, wi, best_en)

    with _FFT_LOCK, torch.no_grad():
        F_tgts_full = [
            torch.fft.rfft(torch.from_numpy(ch).to(dev, dtype=torch.float32), n=n_fft_full, dim=0)
            for ch in tgt_chs
        ]
        F_te_full = [
            torch.fft.rfft(torch.from_numpy(np.sum(ch**2, axis=1).astype(np.float32)).to(dev), n=n_fft_full, dim=0)
            for ch in tgt_chs
        ]

        sep_bins = max(3, int(round(0.60 / dt_bin_sec)))
        scores_work = best.copy()
        ridges: List[Tuple[float, float, float, int, int]] = []
        for _ in range(32):
            bi = int(np.argmax(scores_work))
            sc = float(scores_work[bi])
            if sc < 4.5:
                break
            w0, w1 = int(best_st[bi]), int(best_en[bi])
            dt_approx = float((bi + b_min) * bin_f * FRAME_SEC)
            tw0, tw1 = trim_core_kadane(win_starts, Z_map, w0, w1, dt_approx, win_f=win_f, base=2.6)
            f_st = int(win_starts[tw0])
            f_en = min(T_h, int(win_starts[tw1] + win_f))

            ok, dt_ex, z_h, m_h, _z_1, _m_1 = dual_template_verify_strict(
                H_hyb, H_1hot, active_h, F_tgts_full, F_te_full, T_t, n_fft_full, f_st, f_en, dt_approx,
            )
            if ok and not any(abs(dt_ex - r[0]) <= 0.45 for r in ridges):
                ridges.append((dt_ex, z_h, m_h, tw0, tw1))
            scores_work[max(0, bi - sep_bins) : min(n_dt, bi + sep_bins + 1)] = -1e9

        if not ridges:
            del F_tgts_full, F_te_full
            return []

        cand_dts = [r[0] for r in ridges]
        K = len(cand_dts)
        E = np.zeros((n_w, K + 1), dtype=np.float64)
        tol_f = 6  # ±0.12s
        for k, dt in enumerate(cand_dts):
            for wi, st_f in enumerate(win_starts):
                c_idx = int(round(st_f + dt / FRAME_SEC))
                lo = max(0, c_idx - tol_f)
                hi = min(n_valid_t, c_idx + tol_f + 1)
                if hi <= lo:
                    E[wi, k + 1] = -1e6
                else:
                    E[wi, k + 1] = min(10.0, float(np.max(Z_map[wi, lo:hi]))) - viterbi_base

        dp = np.full((n_w, K + 1), -1e12, dtype=np.float64)
        bp = np.zeros((n_w, K + 1), dtype=np.int32)
        dp[0] = E[0]
        for wi in range(1, n_w):
            prev = dp[wi - 1]
            for s in range(K + 1):
                best_v = -1e18
                best_p = 0
                for p in range(K + 1):
                    pen = 0.0 if p == s else (enter_exit_pen if (p == 0 or s == 0) else switch_dt_pen)
                    v = float(prev[p]) - pen
                    if v > best_v:
                        best_v = v
                        best_p = p
                dp[wi, s] = best_v + E[wi, s]
                bp[wi, s] = best_p

        path = np.zeros(n_w, dtype=np.int32)
        path[-1] = int(np.argmax(dp[-1]))
        for wi in range(n_w - 2, -1, -1):
            path[wi] = bp[wi + 1, path[wi + 1]]

        segs: List[Dict[str, Any]] = []
        wi = 0
        while wi < n_w:
            st_s = int(path[wi])
            if st_s == 0:
                wi += 1
                continue
            w0 = wi
            while wi < n_w and int(path[wi]) == st_s:
                wi += 1
            w1 = wi - 1
            dt = cand_dts[st_s - 1]
            tw0, tw1 = trim_core_kadane(win_starts, Z_map, w0, w1, dt, win_f=win_f, base=2.6)
            f_st = int(win_starts[tw0])
            f_en = min(T_h, int(win_starts[tw1] + win_f))
            ok, dt_ex, z_h, m_h, z_1, m_1 = dual_template_verify_strict(
                H_hyb, H_1hot, active_h, F_tgts_full, F_te_full, T_t, n_fft_full, f_st, f_en, dt,
            )
            if ok:
                segs.append({
                    "src_st": float(win_starts[w0] * FRAME_SEC),
                    "src_en": float(min(T_h, win_starts[w1] + win_f) * FRAME_SEC),
                    "dt": dt_ex,
                    "z_coh": z_h,
                    "m_hyb": m_h,
                    "z_1hot": z_1,
                    "m_1hot": m_1,
                    "n_w": w1 - w0 + 1,
                })
        del F_tgts_full, F_te_full

    # 同偏移守恒合并（|dt1 - dt2| <= 0.45s）
    merged: List[Dict[str, Any]] = []
    for sg in segs:
        if merged and abs(sg["dt"] - merged[-1]["dt"]) <= 0.45:
            prev = merged[-1]
            tot_z = prev["z_coh"] + sg["z_coh"]
            w_dt = (prev["dt"] * prev["z_coh"] + sg["dt"] * sg["z_coh"]) / max(1e-6, tot_z)
            merged[-1] = {
                "src_st": prev["src_st"],
                "src_en": sg["src_en"],
                "dt": w_dt,
                "z_coh": max(prev["z_coh"], sg["z_coh"]),
                "m_hyb": max(prev["m_hyb"], sg["m_hyb"]),
                "z_1hot": max(prev["z_1hot"], sg["z_1hot"]),
                "m_1hot": max(prev["m_1hot"], sg["m_1hot"]),
                "n_w": prev["n_w"] + sg["n_w"],
            }
        else:
            merged.append(sg)

    filtered = filter_subsumed_target_segments(merged)
    return attach_local_dt_curves(filtered, win_starts, Z_map, win_f)


def build_target_fft_cache(
    E_tgts: Sequence[np.ndarray],
    pad_frames: int = 400,
    device: Optional[torch.device] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], int]:
    """预计算目标声道（coop/L/R）FFT 张量，供整句匹配滤波与 SHARED 同步修复高速复用。"""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T_t = int(E_tgts[0].shape[0])
    n_fft = 1 << int(np.ceil(np.log2(max(64, T_t + pad_frames))))
    with _FFT_LOCK, torch.no_grad():
        F_tgts = [torch.fft.rfft(torch.from_numpy(e).to(dev, dtype=torch.float32), n=n_fft, dim=0) for e in E_tgts]
        F_sq = [
            torch.fft.rfft(torch.from_numpy(np.sum(e**2, axis=1).astype(np.float32)).to(dev), n=n_fft, dim=0)
            for e in E_tgts
        ]
    return F_tgts, F_sq, n_fft


def batch_utterance_local_dt_z_fft(
    H: np.ndarray,
    h_sq: np.ndarray,
    F_tgts: Sequence[torch.Tensor],
    F_tgts_sq: Sequence[torch.Tensor],
    T_t: int,
    n_fft: int,
    utt_spans: Sequence[Tuple[int, int]],
    utt_dts: Sequence[float],
    tol_f: int = 3,
    null_rad_f: int = 1200,
    floor_frac: float = 0.05,
) -> np.ndarray:
    """在每句专属局部偏移 dt_local(t) ± tol_f 上做精确 FFT 后最大池化校准匹配滤波 Z 值。"""
    n_u = len(utt_spans)
    if n_u == 0:
        return np.zeros(0, dtype=np.float32)
    dev = F_tgts[0].device
    T_h = int(H.shape[0])
    blk_w = 2 * tol_f + 1
    valid_u: List[Tuple[int, int, int, int, int]] = []
    for idx_u, ((fs0, fs1), dt_u) in enumerate(zip(utt_spans, utt_dts)):
        fs0 = max(0, min(T_h, int(fs0)))
        fs1 = max(fs0, min(T_h, int(fs1)))
        L = fs1 - fs0
        if L >= 3 and L < T_t and float(np.sum(h_sq[fs0:fs1])) >= 1e-6:
            valid_u.append((idx_u, fs0, fs1, L, int(round(float(dt_u) / FRAME_SEC))))
    if not valid_u:
        return np.zeros(n_u, dtype=np.float32)

    z_out = np.zeros(n_u, dtype=np.float32)
    V = int(H.shape[1])
    batch_sz = 24 if dev.type == "cuda" else 8

    with _FFT_LOCK, torch.no_grad():
        for b0 in range(0, len(valid_u), batch_sz):
            chunk = valid_u[b0 : b0 + batch_sz]
            B = len(chunk)
            L_max = max(x[3] for x in chunk)
            h_pad = np.zeros((B, L_max, V), dtype=np.float32)
            he_pad = np.zeros((B, L_max), dtype=np.float32)
            for bi, (_, fs0, fs1, L, _) in enumerate(chunk):
                h_pad[bi, :L] = H[fs0:fs1]
                he_pad[bi, :L] = h_sq[fs0:fs1]
            F_h = torch.fft.rfft(torch.from_numpy(h_pad).to(dev), n=n_fft, dim=1)
            F_he = torch.fft.rfft(torch.from_numpy(he_pad).to(dev), n=n_fft, dim=1)

            win_half = min(null_rad_f, max(60, T_t - 1))
            W_loc = 2 * win_half + 1
            best_z_loc = torch.full((B, W_loc), -1e9, device=dev, dtype=torch.float32)
            valid_loc = torch.zeros((B, W_loc), device=dev, dtype=torch.bool)
            centers = np.array([x[1] + x[4] for x in chunk], dtype=np.int64)
            L_arr = np.array([x[3] for x in chunk], dtype=np.int64)
            rel_grid = np.arange(-win_half, win_half + 1, dtype=np.int64)[None, :]
            t_grid = centers[:, None] + rel_grid
            in_b = (t_grid >= 0) & (t_grid <= (T_t - L_arr[:, None]))
            t_safe_t = torch.from_numpy(np.clip(t_grid, 0, T_t - 1)).to(dev)
            in_b_t = torch.from_numpy(in_b).to(dev)
            excl_r = max(25, tol_f + 10)
            is_null_t = in_b_t & (torch.from_numpy(np.abs(rel_grid) >= excl_r).to(dev))

            for Ft, Fte in zip(F_tgts, F_tgts_sq):
                sc_full = torch.fft.irfft(torch.sum(Ft.unsqueeze(0) * torch.conj(F_h), dim=2), n=n_fft, dim=1)[:, :T_t]
                en_full = torch.fft.irfft(Fte.unsqueeze(0) * torch.conj(F_he), n=n_fft, dim=1)[:, :T_t]
                sc_loc = torch.gather(sc_full, 1, t_safe_t)
                en_loc = torch.gather(en_full, 1, t_safe_t)
                del sc_full, en_full
                en_null = torch.where(is_null_t, en_loc, torch.tensor(float("nan"), device=dev))
                med_e = torch.nanmedian(en_null, dim=1, keepdim=True).values
                med_e = torch.where(torch.isfinite(med_e), med_e, torch.ones_like(med_e))
                fl_e = torch.clamp(floor_frac * med_e, min=1e-4)
                norm_sc = sc_loc / torch.sqrt(torch.maximum(en_loc, fl_e))
                ns_null = torch.where(is_null_t, norm_sc, torch.tensor(float("nan"), device=dev))
                md = torch.nanmedian(ns_null, dim=1, keepdim=True).values
                ma = torch.nanmedian(torch.abs(ns_null - md), dim=1, keepdim=True).values * 1.4826 + 1e-5
                z_ch = (norm_sc - md) / ma
                fin = in_b_t & torch.isfinite(z_ch)
                best_z_loc = torch.where(fin & (z_ch > best_z_loc), z_ch, best_z_loc)
                valid_loc |= fin

            tgt_slice = torch.where(
                valid_loc[:, win_half - tol_f : win_half + tol_f + 1],
                best_z_loc[:, win_half - tol_f : win_half + tol_f + 1],
                torch.tensor(-1e9, device=dev),
            )
            tgt_max = torch.max(tgt_slice, dim=1).values
            tgt_ok = valid_loc[:, win_half - tol_f : win_half + tol_f + 1].any(dim=1)
            left_end = max(0, win_half - excl_r)
            n_lb = left_end // blk_w
            right_st = min(W_loc, win_half + excl_r + 1)
            n_rb = max(0, W_loc - right_st) // blk_w
            null_blks: List[torch.Tensor] = []
            if n_lb > 0:
                lb_z = torch.where(
                    valid_loc[:, : n_lb * blk_w],
                    best_z_loc[:, : n_lb * blk_w],
                    torch.tensor(-1e9, device=dev),
                )
                lb_ok = valid_loc[:, : n_lb * blk_w].view(B, n_lb, blk_w).any(dim=2)
                null_blks.append(
                    torch.where(lb_ok, lb_z.view(B, n_lb, blk_w).max(dim=2).values, torch.tensor(float("nan"), device=dev))
                )
            if n_rb > 0:
                rb_z = torch.where(
                    valid_loc[:, right_st : right_st + n_rb * blk_w],
                    best_z_loc[:, right_st : right_st + n_rb * blk_w],
                    torch.tensor(-1e9, device=dev),
                )
                rb_ok = valid_loc[:, right_st : right_st + n_rb * blk_w].view(B, n_rb, blk_w).any(dim=2)
                null_blks.append(
                    torch.where(rb_ok, rb_z.view(B, n_rb, blk_w).max(dim=2).values, torch.tensor(float("nan"), device=dev))
                )
            if null_blks:
                null_cat = torch.cat(null_blks, dim=1)
                med_b = torch.nanmedian(null_cat, dim=1).values
                mad_b = torch.nanmedian(torch.abs(null_cat - med_b[:, None]), dim=1).values * 1.4826 + 1e-4
                z_b = torch.where(
                    tgt_ok & torch.isfinite(med_b), (tgt_max - med_b) / mad_b, torch.zeros_like(tgt_max)
                ).cpu().numpy()
            else:
                z_b = np.zeros(B, dtype=np.float32)

            for bi, (idx_u, _, _, _, _) in enumerate(chunk):
                z_out[idx_u] = float(z_b[bi])
            del F_h, F_he
    return z_out
