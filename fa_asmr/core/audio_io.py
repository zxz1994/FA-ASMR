# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 统一音频探测与解码层（原生后端优先 + FFmpeg 流式兜底）。

设计目标：
- WAV / FLAC / MP3 / OGG 等原生支持格式继续走 soundfile / torchaudio 直读，
  保持零额外开销与逐比特一致的既有声学行为；
- 当 Windows 下缺少对应编解码后端（常见于 .m4a / .aac / .wma / .opus 等格式）时，
  自动定位系统 PATH 或程序目录内的 ffmpeg/ffprobe，通过匿名管道流式解码为 float32 PCM，
  无需落盘临时大文件；
- 若未检测到 ffmpeg，给出清晰可执行的多语言友好错误提示。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_FFMPEG_LIKELY_EXTS = frozenset({".m4a", ".aac", ".wma", ".opus", ".mp4", ".mka", ".webm"})
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_AUDIO_STREAM_RE = re.compile(r"Audio:.*?,\s*(\d+)\s*Hz,\s*([^,\r\n]+)")


def _search_roots() -> list[str]:
    roots: list[str] = []
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        meipass = getattr(sys, "_MEIPASS", "")
        roots.extend([exe_dir, os.path.join(exe_dir, "tools"), os.path.join(exe_dir, "bin")])
        if meipass:
            roots.extend([meipass, os.path.join(meipass, "bin")])
    else:
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        roots.extend([repo_root, os.path.join(repo_root, "tools"), os.path.join(repo_root, "bin")])
    return roots


def find_ffmpeg_binary(name: str = "ffmpeg") -> Optional[str]:
    """定位 ffmpeg / ffprobe 可执行文件路径（支持环境变量、程序目录与系统 PATH）。"""
    env_key = "FA_ASMR_FFMPEG" if name == "ffmpeg" else "FA_ASMR_FFPROBE"
    env_val = os.environ.get(env_key, "").strip()
    if env_val and os.path.isfile(env_val):
        return env_val

    exe_names = [f"{name}.exe", name] if sys.platform == "win32" else [name]
    for root in _search_roots():
        for fn in exe_names:
            cand = os.path.join(root, fn)
            if os.path.isfile(cand):
                return cand

    found = shutil.which(name)
    if found:
        return found
    if sys.platform == "win32":
        return shutil.which(f"{name}.exe")
    return None


def _subprocess_kwargs() -> dict:
    kw: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kw


def _parse_channels_label(label: str) -> int:
    s = (label or "").strip().lower()
    if "mono" in s or s == "1 channels":
        return 1
    if "stereo" in s or "2 channels" in s:
        return 2
    m = re.search(r"(\d+)\s*channels?", s)
    if m:
        return max(1, int(m.group(1)))
    if "5.1" in s:
        return 6
    if "7.1" in s:
        return 8
    return 2


def probe_audio_via_ffmpeg(audio_path: str) -> Tuple[int, int, float]:
    """通过 ffprobe 或 ffmpeg -i 获取 (sample_rate, channels, duration_sec)。"""
    ffprobe = find_ffmpeg_binary("ffprobe")
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate,channels,duration:format=duration",
                "-of", "json",
                str(audio_path),
            ],
            **_subprocess_kwargs(),
        )
        if res.returncode == 0 and res.stdout:
            try:
                data = json.loads(res.stdout.decode("utf-8", errors="replace"))
                streams = data.get("streams") or []
                fmt = data.get("format") or {}
                if streams:
                    st = streams[0]
                    sr = int(st.get("sample_rate") or 0)
                    ch = int(st.get("channels") or 2)
                    dur_raw = st.get("duration") or fmt.get("duration") or 0.0
                    dur = float(dur_raw) if dur_raw not in (None, "", "N/A") else 0.0
                    if sr > 0:
                        return sr, max(1, ch), max(0.0, dur)
            except Exception:
                pass

    ffmpeg = find_ffmpeg_binary("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("未检测到 ffmpeg / ffprobe")

    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(audio_path)],
        **_subprocess_kwargs(),
    )
    stderr_txt = (res.stderr or b"").decode("utf-8", errors="replace")
    m_st = _AUDIO_STREAM_RE.search(stderr_txt)
    if not m_st:
        raise RuntimeError(f"ffmpeg 无法解析音频流元数据: {audio_path}")
    sr = int(m_st.group(1))
    ch = _parse_channels_label(m_st.group(2))
    dur = 0.0
    m_dur = _DURATION_RE.search(stderr_txt)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    return sr, max(1, ch), max(0.0, dur)


def decode_audio_via_ffmpeg(
    audio_path: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """通过 ffmpeg 管道将任意支持格式流式解码为 (channels, samples) float32 numpy 数组。"""
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    if not ffmpeg:
        ext = os.path.splitext(str(audio_path))[1].lower() or "该格式"
        raise RuntimeError(
            f"当前内置解码后端不支持 {ext} 格式，且未检测到 ffmpeg。"
            "请将 ffmpeg.exe 放到程序同级目录（或加入系统 PATH），"
            "或者先将音频转为 .flac / .wav 后再处理。"
        )

    sr, channels, dur_tot = probe_audio_via_ffmpeg(str(audio_path))
    st = max(0.0, float(start_sec or 0.0))
    if end_sec is not None:
        en = float(end_sec)
        if dur_tot > 0.0:
            en = min(en, dur_tot)
        if en <= st:
            raise ValueError(f"无效时间区间: start={start_sec}, end={end_sec} (总时长 {dur_tot:.2f}s)")
        seg_dur = en - st
    else:
        seg_dur = None

    cmd = [ffmpeg, "-v", "error", "-nostdin"]
    if st > 0.0:
        cmd += ["-ss", f"{st:.6f}"]
    cmd += ["-i", str(audio_path)]
    if seg_dur is not None:
        cmd += ["-t", f"{seg_dur:.6f}"]
    cmd += [
        "-vn", "-sn", "-dn",
        "-ac", str(channels),
        "-ar", str(sr),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]

    res = subprocess.run(cmd, **_subprocess_kwargs())
    if res.returncode != 0:
        err_msg = (res.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg 解码音频失败 ({audio_path}): {err_msg or f'exit={res.returncode}'}")

    raw = res.stdout or b""
    frame_bytes = 4 * channels
    usable = (len(raw) // frame_bytes) * frame_bytes
    if usable <= 0:
        raise ValueError(f"音频解码后为空（0 采样）: {audio_path}")

    pcm = np.frombuffer(raw[:usable], dtype="<f4").reshape(-1, channels)
    return np.ascontiguousarray(pcm.T, dtype=np.float32), int(sr)


def _format_decode_error(audio_path: str, orig_err: Exception, fallback_err: Exception) -> RuntimeError:
    ext = os.path.splitext(str(audio_path))[1].lower()
    if ext in _FFMPEG_LIKELY_EXTS and not find_ffmpeg_binary("ffmpeg"):
        return RuntimeError(
            f"无法解码 {ext} 音频 ({os.path.basename(str(audio_path))})："
            "Windows 内置 soundfile/torchaudio 后端不支持该封装格式，且未检测到 ffmpeg。"
            "请将 ffmpeg.exe 放到程序同级目录或系统 PATH 中，或转换为 .flac / .wav。"
        )
    return RuntimeError(
        f"音频解码失败 ({audio_path}): 原生后端={type(orig_err).__name__}: {orig_err}; "
        f"FFmpeg 回退={type(fallback_err).__name__}: {fallback_err}"
    )


def probe_audio_duration(audio_path: str | Path) -> float:
    """获取音频总时长（秒）：soundfile -> torchaudio -> ffprobe/ffmpeg。"""
    p = str(audio_path)
    try:
        import soundfile as sf
        info = sf.info(p)
        return (info.frames / float(info.samplerate)) if info.samplerate > 0 else 0.0
    except Exception:
        pass
    try:
        import torchaudio
        info = torchaudio.info(p)
        return (info.num_frames / float(info.sample_rate)) if info.sample_rate > 0 else 0.0
    except Exception as orig_err:
        try:
            _sr, _ch, dur = probe_audio_via_ffmpeg(p)
            return float(dur)
        except Exception as fb_err:
            raise _format_decode_error(p, orig_err, fb_err) from orig_err


def load_audio_numpy(
    audio_path: str | Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """读取完整或局部音频为 (channels, samples) float32 numpy 数组。"""
    p = str(audio_path)
    try:
        import soundfile as sf
        info = sf.info(p)
        sr = int(info.samplerate)
        total_f = int(info.frames)
        f_start = max(0, int(round((start_sec or 0.0) * sr)))
        f_stop = total_f if end_sec is None else min(total_f, int(round(end_sec * sr)))
        if f_stop <= f_start:
            raise ValueError(f"无效时间区间: start={start_sec}, end={end_sec} (总时长 {total_f / sr:.2f}s)")
        data, sr = sf.read(p, start=f_start, stop=f_stop, dtype="float32", always_2d=True)
        return data.T, int(sr)
    except ValueError:
        raise
    except Exception:
        pass

    try:
        import torchaudio
        info = torchaudio.info(p)
        sr = int(info.sample_rate)
        total_f = int(info.num_frames)
        f_start = max(0, int(round((start_sec or 0.0) * sr)))
        f_stop = total_f if end_sec is None else min(total_f, int(round(end_sec * sr)))
        if f_stop <= f_start:
            raise ValueError(f"无效时间区间: start={start_sec}, end={end_sec}")
        wav, sr = torchaudio.load(p, frame_offset=f_start, num_frames=f_stop - f_start)
        return wav.detach().cpu().numpy().astype(np.float32), int(sr)
    except ValueError:
        raise
    except Exception as orig_err:
        try:
            return decode_audio_via_ffmpeg(p, start_sec=start_sec, end_sec=end_sec)
        except Exception as fb_err:
            raise _format_decode_error(p, orig_err, fb_err) from orig_err


def load_audio_torch(audio_path: str | Path):
    """读取音频为 PyTorch Tensor (channels, samples) float32 与 sample_rate。

    原生支持格式（WAV/FLAC/MP3/OGG）直走 torchaudio.load，保持既有声学行为 100% 不变；
    仅当原生后端解码失败时自动回退至 FFmpeg 管道解码。
    """
    import torch
    import torchaudio

    p = str(audio_path)
    try:
        return torchaudio.load(p)
    except Exception as orig_err:
        try:
            arr, sr = decode_audio_via_ffmpeg(p)
            return torch.from_numpy(arr), int(sr)
        except Exception as fb_err:
            raise _format_decode_error(p, orig_err, fb_err) from orig_err
