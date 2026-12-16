# -*- coding: utf-8 -*-
"""统一音频解码回退、取消中断、便携 CLI 路由、GUI 增强与 Stage 1 PDF 提取工具单元测试。"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
for _p in (REPO_ROOT, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fa_asmr.core.audio_io as audio_io  # noqa: E402
import extract_pdf_script as pdf_ext  # noqa: E402


class TestAudioIOWithFFmpegFallback(unittest.TestCase):
    def test_native_wav_probe_and_sliced_load(self):
        import soundfile as sf

        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.25 * np.sin(2 * np.pi * 440 * t), 0.25 * np.cos(2 * np.pi * 440 * t)], axis=1)
        with tempfile.TemporaryDirectory() as td:
            wav_p = os.path.join(td, "sample.wav")
            sf.write(wav_p, stereo, sr)

            dur = audio_io.probe_audio_duration(wav_p)
            self.assertAlmostEqual(dur, 1.0, places=2)

            arr, out_sr = audio_io.load_audio_numpy(wav_p, start_sec=0.25, end_sec=0.75)
            self.assertEqual(out_sr, sr)
            self.assertEqual(arr.shape, (2, 8000))

            twav, tsr = audio_io.load_audio_torch(wav_p)
            self.assertEqual(tsr, sr)
            self.assertEqual(tuple(twav.shape), (2, sr))

    def test_ffmpeg_pipe_decode_fallback_for_m4a(self):
        pcm_interleaved = np.array([[0.1, -0.1], [0.2, -0.2], [0.3, -0.3], [0.4, -0.4]], dtype="<f4")
        probe_json = json.dumps({
            "streams": [{"sample_rate": "44100", "channels": 2, "duration": "2.5"}],
            "format": {"duration": "2.5"},
        }).encode("utf-8")

        def _fake_run(cmd, **_kw):
            exe = os.path.basename(cmd[0]).lower()
            if "ffprobe" in exe:
                return subprocess.CompletedProcess(cmd, 0, stdout=probe_json, stderr=b"")
            return subprocess.CompletedProcess(cmd, 0, stdout=pcm_interleaved.tobytes(), stderr=b"")

        with mock.patch.object(audio_io, "find_ffmpeg_binary", side_effect=lambda name="ffmpeg": f"/fake/{name}"), \
             mock.patch.object(audio_io.subprocess, "run", side_effect=_fake_run):
            arr, sr = audio_io.decode_audio_via_ffmpeg("demo.m4a", start_sec=0.5, end_sec=1.5)
            self.assertEqual(sr, 44100)
            self.assertEqual(arr.shape, (2, 4))
            self.assertAlmostEqual(float(arr[0, 1]), 0.2, places=5)
            self.assertAlmostEqual(float(arr[1, 3]), -0.4, places=5)

    def test_missing_ffmpeg_reports_clear_guidance_for_m4a(self):
        with mock.patch.object(audio_io, "find_ffmpeg_binary", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                audio_io.load_audio_numpy("nonexistent_sample.m4a")
            self.assertIn("ffmpeg", str(ctx.exception).lower())
            self.assertIn(".m4a", str(ctx.exception).lower())


class TestCancellationAndGuiUpgrades(unittest.TestCase):
    def test_align_model_cancel_event_is_thread_local(self):
        import fa_asmr.aligners.align_model as am

        ev = threading.Event()
        self.assertFalse(am.is_alignment_cancelled())
        am.set_active_cancel_event(ev)
        try:
            self.assertFalse(am.is_alignment_cancelled())
            ev.set()
            self.assertTrue(am.is_alignment_cancelled())
        finally:
            am.set_active_cancel_event(None)
        self.assertFalse(am.is_alignment_cancelled())

    def test_run_pipeline_respects_pre_set_cancel_event(self):
        from fa_asmr.pipeline.runner import run_pipeline

        ev = threading.Event()
        ev.set()
        summary = {}
        ok, out_path, err = run_pipeline(
            script_path="dummy.txt",
            audio_path="dummy.wav",
            lora_path=None,
            log_callback=None,
            progress_callback=None,
            echo_stdout=False,
            summary_out=summary,
            cancel_event=ev,
        )
        self.assertFalse(ok)
        self.assertIsNone(out_path)
        self.assertEqual(err, "CANCELLED")
        self.assertTrue(summary.get("cancelled"))

    def test_gui_output_dir_persistence_and_audit_badges(self):
        import tkinter as tk
        from fa_asmr.pipeline import pairing
        import fa_asmr.ui.console as ui

        try:
            root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(f"当前环境无可用 Tk 显示: {e}")
            return

        root.withdraw()
        with tempfile.TemporaryDirectory() as td:
            txt_p = os.path.join(td, "01_test.txt")
            wav_p = os.path.join(td, "01_test.wav")
            out_dir = os.path.join(td, "out_subs")
            os.makedirs(out_dir, exist_ok=True)
            with open(txt_p, "w", encoding="utf-8") as f:
                f.write("こんにちは\n")
            open(wav_p, "wb").close()
            settings_p = os.path.join(td, "settings.json")

            captured_kwargs = {}

            def _fake_pipeline(**kw):
                captured_kwargs.update(kw)
                if isinstance(kw.get("summary_out"), dict):
                    kw["summary_out"]["audit"] = {
                        "priority_review_count": 2,
                        "suspect_clauses_count": 3,
                        "unaligned_speech_gaps_count": 1,
                        "track_median_score": -0.42,
                        "priority_review": [{"start": 10.2, "end": 12.5, "reason": "low_score"}],
                    }
                return True, os.path.join(out_dir, "01_test.lrc"), None

            ctx = SimpleNamespace(
                root=root,
                script_dir=REPO_ROOT,
                settings_file=settings_p,
                cuda_ok=False,
                has_dnd=False,
                dnd_files=None,
                pil=False,
                auto_pair_files=pairing.auto_pair_files,
                run_pipeline=_fake_pipeline,
                lora_path="",
                release_gpu=lambda: None,
                is_running=lambda: bool(getattr(root, "_fa_running", False)),
                start_worker=lambda target: target(),
            )
            try:
                ui.build_ui(ctx)
                console = root._fa_ui
                console.matrix.add_files_to_list([txt_p, wav_p])
                console.output_dir_var.set(out_dir)
                console._refresh_output_dir_display()

                console._run_all()
                # 同步消费 UI 事件队列，确保 set_task_audit 生效
                console._drain_ui_events()

                self.assertEqual(captured_kwargs.get("output_dir"), out_dir)
                self.assertTrue(captured_kwargs.get("enable_audit"))
                self.assertIsNotNone(captured_kwargs.get("cancel_event"))

                task = next(iter(console.matrix.task_store.values()))
                self.assertEqual(task.get("status"), "done")
                self.assertEqual(task.get("output_dir"), out_dir)
                self.assertEqual(task.get("audit_info", {}).get("priority_count"), 2)

                console._on_close()
                saved = json.loads(open(settings_p, "r", encoding="utf-8").read())
                self.assertEqual(saved.get("output_dir"), out_dir)
            finally:
                try:
                    if root.winfo_exists():
                        root.destroy()
                except tk.TclError:
                    pass


class TestStage1PdfExtractor(unittest.TestCase):
    def test_vertical_clustering_color_speakers_unwrap_and_page_number_filter(self):
        # 模拟一页竖排 PDF（高 600pt）：
        # - 右列 (x≈400): 黑色 澄華 触底长句未收尾 (y0=60..y1=550)
        # - 中列 (x≈360): 黑色 澄華 顶格续写 (y0=65..y1=210) -> 应自动拼接到上一行
        # - 蓝列 (x≈320): 蓝色 SE 提示 -> 映射为 IGNORE 应被丢弃
        # - 左列 (x≈280): 红色 天音 含竖排标点与内联注音 漢字（かんじ）
        # - 页脚 (y=565, size=9.0): "- 12 -" 应被联合过滤掉
        spans = [
            pdf_ext.TextSpan("ねぇ、今日は", 396, 60, 408, 300, 12.0, "#000000"),
            pdf_ext.TextSpan("ずっとそばに", 397, 310, 409, 550, 12.0, "#000000"),
            pdf_ext.TextSpan("いてくれる？", 356, 65, 368, 210, 12.0, "#000000"),
            pdf_ext.TextSpan("（SE：衣擦れ）", 316, 80, 328, 220, 10.0, "#0000ff"),
            pdf_ext.TextSpan("﹁秘密（ひみつ）︙だよ♡﹂", 276, 70, 288, 260, 12.0, "#ff0000"),
            pdf_ext.TextSpan("- 12 -", 200, 565, 240, 578, 9.0, "#000000"),
        ]
        pages_data = [{"page": 1, "width": 450.0, "height": 600.0, "spans": spans}]

        insp = pdf_ext.inspect_pdf_pages(1, pages_data)
        self.assertEqual(insp["dominant_direction"], "vertical")
        self.assertEqual(insp["detected_page_numbers"], 1)
        self.assertTrue(any(c["hex"] == "#ff0000" for c in insp["colors"]))

        cmap = pdf_ext.parse_color_map("#000000=澄華,#ff0000=天音,#0000ff=IGNORE")
        lines, stats = pdf_ext.extract_script_from_pages(
            pages_data,
            direction="vertical",
            col_tol=5.5,
            color_map=cmap,
            ruby_mode="convert",
        )
        self.assertEqual(stats["filtered_page_numbers"], 1)
        self.assertEqual(
            lines,
            [
                "〖澄華〗",
                "ねぇ、今日はずっとそばにいてくれる？",
                "〖天音〗",
                "「{秘密|ひみつ}…だよ♡」",
            ],
        )

    def test_inline_ruby_modes_and_vertical_punctuation(self):
        raw = "﹁眼鏡（めがね）︙外して（小声）﹂"
        norm = pdf_ext.normalize_vertical_punctuation(raw)
        self.assertEqual(norm, "「眼鏡（めがね）…外して（小声）」")
        # 只转换纯假名括号注音，不误伤含汉字的（小声）
        self.assertEqual(pdf_ext.handle_inline_ruby(norm, "convert"), "「{眼鏡|めがね}…外して（小声）」")
        self.assertEqual(pdf_ext.handle_inline_ruby(norm, "strip"), "「眼鏡…外して（小声）」")
        self.assertEqual(pdf_ext.handle_inline_ruby(norm, "keep"), norm)


class TestPortableSubcommandRouting(unittest.TestCase):
    def test_gui_launcher_routes_subs_and_spatial_sep_help(self):
        # 在独立子进程里测试 --subs --help 与 --spatial-sep --help，避免污染主进程 sys.excepthook
        gui_py = os.path.join(REPO_ROOT, "FA-ASMR_GUI.py")
        for flag in ("--subs", "--spatial-sep"):
            res = subprocess.run(
                [sys.executable, gui_py, flag, "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )
            self.assertEqual(res.returncode, 0, msg=f"{flag} --help 失败: {res.stderr}")
            self.assertIn("usage:", res.stdout.lower())


if __name__ == "__main__":
    unittest.main()
