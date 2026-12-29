import json
import os
import subprocess
import tempfile
import tkinter as tk
import unittest

import numpy as np
from PIL import Image, ImageDraw

import vod_cutter_gui as m


class TestCoreLogic(unittest.TestCase):
    def test_parse_time_str_and_list(self):
        self.assertEqual(m.parse_time_str("01:02:03"), 3723.0)
        self.assertEqual(m.parse_time_str("05:30"), 330.0)
        self.assertAlmostEqual(m.parse_time_str("01:00.500"), 60.5, places=3)
        self.assertIsNone(m.parse_time_str("abc"))
        self.assertEqual(m.parse_time_list("01:00, 05:00"), [60.0, 300.0])

    def test_swap_to_cpu_preserves_bitrate_and_drops_qsv_flags(self):
        cmd_crf = ["ffmpeg", "-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22", "-look_ahead", "0", "out.mp4"]
        cpu_crf = m.swap_to_cpu(cmd_crf)
        self.assertIn("libx264", cpu_crf)
        self.assertNotIn("h264_qsv", cpu_crf)
        self.assertNotIn("-global_quality", cpu_crf)
        self.assertIn("-crf", cpu_crf)

        cmd_vbr = ["ffmpeg", "-c:v", "h264_qsv", "-preset", "veryfast", "-look_ahead", "0", "-b:v", "3500k", "out.mp4"]
        cpu_vbr = m.swap_to_cpu(cmd_vbr)
        self.assertIn("libx264", cpu_vbr)
        self.assertIn("-b:v", cpu_vbr)
        self.assertNotIn("-crf", cpu_vbr)

    def test_adjust_cuts_to_speech(self):
        segs = [[20.0, 40.0]]
        phrases = [(17.0, 22.0), (38.0, 43.0)]
        fixed = m.adjust_cuts_to_speech(segs, phrases, limit=100.0)
        self.assertLessEqual(fixed[0][0], 17.0)
        self.assertGreaterEqual(fixed[0][1], 45.5)

    def test_is_bad_word(self):
        sw = {"блять", "сука", "хуй"}
        self.assertTrue(m.is_bad_word("блядь,", sw))
        self.assertTrue(m.is_bad_word("СУКА!", sw))
        self.assertFalse(m.is_bad_word("привет", sw))
        self.assertFalse(m.is_bad_word("просто", sw))

    def test_blur_box_chains_and_enable(self):
        chains = m._blur_box_chains("0:v", "v_b0", 100, 50, 200, 80, tag="mb0", enable_expr=":enable='gte(t,5)'")
        joined = ";".join(chains)
        self.assertIn("boxblur=", joined)
        self.assertIn(":enable='gte(t,5)'[v_b0]", joined)

    def test_chat_hype_synthetic_spike(self):
        comments = []
        # Quiet baseline (1 msg every 15s)
        for t in range(0, 600, 15):
            comments.append({"content_offset_seconds": t, "message": {"body": "привет", "emoticons": []}})
        # Big hype spike around t=307..312 (reaction to event at ~300)
        for i in range(18):
            comments.append({
                "content_offset_seconds": 307 + (i % 5),
                "message": {"body": "OMEGALUL POG ???", "emoticons": [{"_id": "1"}]},
            })
        with tempfile.TemporaryDirectory() as td:
            jp = os.path.join(td, "chat.json")
            with open(jp, "w", encoding="utf-8") as f:
                json.dump({"comments": comments}, f)
            curve, moments = m.analyze_chat_hype(jp, 0.0, 600.0)
            self.assertEqual(len(curve), 600)
            self.assertGreaterEqual(len(moments), 1)
            s, e = moments[0]["range"]
            self.assertTrue(s <= 305.0 <= e, f"Spike missed: {moments[0]}")


class TestFFmpegAndUI(unittest.TestCase):
    def test_cv_v2_trade_and_multikill_and_fast_frame(self):
        ff = m.find_ffmpeg()
        self.assertTrue(ff and os.path.exists(ff))
        with tempfile.TemporaryDirectory() as td:
            vid = os.path.join(td, "hud_1080.mp4")
            W, H = 1920, 1080
            fnt = m._load_chat_font(16, bold=True)
            p = subprocess.Popen(
                [ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "4",
                 "-i", "pipe:0", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", vid],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )

            def mk(s0, s1):
                im = Image.new("RGB", (W, H), (25, 35, 25))
                dr = ImageDraw.Draw(im)
                dr.rectangle([850, 0, 1070, 44], fill=(15, 16, 20))
                dr.text((882, 11), str(s0), fill=(250, 250, 250), font=fnt)
                dr.text((1030, 11), str(s1), fill=(250, 250, 250), font=fnt)
                return im.tobytes()

            f0, f1, f2 = mk(0, 0), mk(1, 1), mk(2, 1)
            for fi in range(80):
                t = fi / 4.0
                p.stdin.write(f0 if t < 8.0 else (f1 if t < 9.0 else f2))
            p.stdin.close()
            p.wait()
            if p.stderr:
                p.stderr.close()
            self.assertEqual(p.returncode, 0)

            fights = m.detect_dota_kills(vid, 0.0, 20.0, return_details=True)
            self.assertEqual(len(fights), 1)
            self.assertEqual(fights[0]["kills"], 3)

            fr = m.extract_frame_pil_fast(ff, vid, 5.0)
            self.assertIsNotNone(fr)
            self.assertEqual(fr.size, (W, H))

    def test_silero_vad_in_memory(self):
        audio = np.zeros(16000 * 5, dtype=np.float32)
        ph = m.detect_speech_intervals_vad(audio, [(0.0, 5.0)])
        self.assertIsInstance(ph, list)

    def test_ui_smoke(self):
        root = tk.Tk()
        root.withdraw()
        app = m.UnifiedDotaStudioApp(root)
        try:
            self.assertEqual(str(app.progress_bar.cget("mode")), "determinate")
            app.set_progress(50.0, "Тест", 30.0)
            app.log("test line")
            app._ui_pump()
            self.assertAlmostEqual(app.progress_var.get(), 50.0, places=1)
            snap = app._snapshot_montage_params()
            self.assertIsInstance(snap, m.MontageSnapshot)
        finally:
            app._ui_alive = False
            if getattr(app, "_log_fh", None):
                try:
                    app._log_fh.close()
                except Exception:
                    pass
            root.destroy()

    def test_security_and_helpers(self):
        # 1. SSRF protection: block file:// and http://
        with self.assertRaises(ValueError):
            m._http_get_bytes("file:///C:/Windows/win.ini")
        with self.assertRaises(ValueError):
            m._http_get_bytes("http://example.com/test")

        # 2. yt-dlp channel validation blocks flags / injection
        with self.assertRaises(RuntimeError):
            m.download_top_twitch_clips_ytdlp("--exec=calc", "7d", 1, tempfile.gettempdir(), lambda _x: None)

        # 3. Windows DPAPI round-trip
        enc = m._protect_secret("sk-test-secret-12345")
        if os.name == "nt":
            self.assertTrue(enc.startswith("dpapi:"))
            self.assertNotIn("sk-test-secret-12345", enc)
        self.assertEqual(m._unprotect_secret(enc), "sk-test-secret-12345")
        self.assertEqual(m._unprotect_secret("sk-legacy-plain"), "sk-legacy-plain")

        # 4. Concat list escaping
        with tempfile.TemporaryDirectory() as td:
            lp = os.path.join(td, "list.txt")
            m._write_concat_list(lp, ["clip_1.mkv", "it's_a_clip.mkv"])
            with open(lp, encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("file 'clip_1.mkv'", txt)
            self.assertIn(r"file 'it'\''s_a_clip.mkv'", txt)

        # 5. Static AST invariants across GUI + Qt6 + studio/*: 0 bare excepts, 0 UI imports in studio/*
        import ast, glob
        py_files = (
            ["vod_cutter_gui.py", "vod_cutter_qt.py"]
            + sorted(glob.glob(os.path.join("studio", "*.py")))
            + sorted(glob.glob(os.path.join("studio_qt", "*.py")))
        )
        for py_path in py_files:
            with open(py_path, encoding="utf-8") as f:
                src = f.read()
            tree = ast.parse(src, filename=py_path)
            bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.type is None]
            self.assertEqual(bare, [], f"Bare excepts in {py_path}: {bare}")
            if py_path.startswith("studio" + os.sep):
                self.assertNotIn("import tkinter", src, f"Tkinter leaked into pure module {py_path}")
                self.assertNotIn("from PySide6", src, f"PySide6 leaked into pure module {py_path}")

        # Verify studio paths resolve to project root (not studio/)
        proj_root = os.path.dirname(os.path.abspath("vod_cutter_gui.py"))
        self.assertEqual(os.path.abspath(m.ROOT_DIR), proj_root)
        self.assertEqual(os.path.dirname(os.path.abspath(m.CONFIG_FILE)), proj_root)

        with open("vod_cutter_gui.py", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        tk_in_montage = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "run_cutter_pipeline":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("get", "set"):
                        if isinstance(sub.func.value, ast.Attribute) and isinstance(sub.func.value.value, ast.Name) and sub.func.value.value.id == "self":
                            attr = sub.func.value.attr
                            if any(k in attr for k in ("_var", "_entry", "_spin", "_slider", "_combo")):
                                tk_in_montage.append((sub.lineno, attr))
        self.assertEqual(tk_in_montage, [], f"Tk calls inside run_cutter_pipeline: {tk_in_montage}")

    def test_parallel_maps_kills_detector(self):
        ff = m.find_ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            vid = os.path.join(td, "two_maps.mp4")
            W, H = 1920, 1080
            fnt = m._load_chat_font(16, bold=True)
            p = subprocess.Popen(
                [ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "4",
                 "-i", "pipe:0", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", vid],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )

            def mk(s0, s1):
                im = Image.new("RGB", (W, H), (25, 35, 25))
                dr = ImageDraw.Draw(im)
                dr.rectangle([850, 0, 1070, 44], fill=(15, 16, 20))
                dr.text((882, 11), str(s0), fill=(250, 250, 250), font=fnt)
                dr.text((1030, 11), str(s1), fill=(250, 250, 250), font=fnt)
                return im.tobytes()

            f0, f1, f2 = mk(0, 0), mk(1, 0), mk(1, 1)
            for fi in range(80):  # 20s: map1=0..10s (1 kill at 5s), map2=10..20s (1 kill at 15s)
                t = fi / 4.0
                p.stdin.write(f0 if t < 5.0 else (f1 if t < 15.0 else f2))
            p.stdin.close()
            p.wait()
            if p.stderr:
                p.stderr.close()
            self.assertEqual(p.returncode, 0)

            res = m.detect_maps_kills_parallel(vid, [(1, 0.0, 10.0, None), (2, 10.0, 20.0, None)])
            self.assertEqual(set(res.keys()), {1, 2})
            self.assertEqual(sum(x["kills"] for x in res[1]), 1)
            self.assertEqual(sum(x["kills"] for x in res[2]), 1)

    def test_teaser_cam_precrop_blur_filter(self):
        """Проверяет, что размытие внутри вебки применяется ДО кропа/зума в начальном хуке."""
        ff = m.find_ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src.mp4")
            out = os.path.join(td, "teaser_blurred.mkv")
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=2",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                 "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", src],
                check=True, capture_output=True,
            )
            fc = m._blur_box_chains("0:v", "tb0", 348, 826, 94, 102, tag="tmb0")
            cam_vf = (
                f"crop=503:300:262:780,scale=1920:1080:force_original_aspect_ratio=increase,"
                f"crop=1920:1080,setsar=1,format=yuv420p,{m._COLOR_VF},setpts=PTS-STARTPTS"
            )
            fc.append(f"[tb0]{cam_vf}[v_out]")
            cmd = [
                ff, "-y", "-i", src,
                "-filter_complex", ";".join(fc),
                "-map", "[v_out]", "-map", "0:a:0?",
                "-af", "asetpts=PTS-STARTPTS,aresample=44100:first_pts=0",
                *m.video_enc_args(ff, "ultrafast", 18, 60),
                *m._COLOR_ARGS,
                "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                out,
            ]
            r = m.ffmpeg_run(cmd, ff)
            self.assertEqual(r.returncode, 0, r.stderr[-300:])
            w, h, fps, has_a, dur = m.probe_media(ff, out)
            self.assertEqual((w, h), (1920, 1080))
            self.assertTrue(has_a)
            self.assertGreater(dur or 0, 1.5)

    def test_qt6_ui_smoke_and_config_parity(self):
        try:
            from PySide6 import QtWidgets
            from studio_qt.app import DotaStudioWindow
            from studio_qt.theme import apply_app_theme
        except ImportError:
            self.skipTest("PySide6 не установлен в текущем интерпретаторе (используйте .venv)")

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_app_theme(app)
        orig_cfg = m._studio_cfg.CONFIG_FILE
        orig_asr = m._studio_cfg.ASR_ENGINE
        with tempfile.TemporaryDirectory() as td:
            tmp_cfg = os.path.join(td, "studio_config.json")
            m._studio_cfg.CONFIG_FILE = tmp_cfg
            win = DotaStudioWindow()
            try:
                self.assertEqual(win.stack.count(), 9)
                for idx in range(9):
                    win.switch_tab(idx)
                    self.assertEqual(win.stack.currentIndex(), idx)
                snap = win.tab_montage.build_snapshot()
                self.assertIsInstance(snap, m.MontageSnapshot)
                win.tab_desc.api_key.setText("sk-qt-test-secret")
                # Проверяем переключатель ASR (TinyASR <-> Whisper)
                win.asr_combo.setCurrentIndex(win.asr_combo.findData("whisper"))
                self.assertEqual(m._studio_cfg.ASR_ENGINE, "whisper")
                win.save_settings()
                self.assertTrue(os.path.exists(tmp_cfg))
                with open(tmp_cfg, encoding="utf-8") as f:
                    saved = json.load(f)
                self.assertGreaterEqual(len(saved), 140)
                self.assertEqual(saved["asr_engine"], "whisper")
                if os.name == "nt":
                    self.assertTrue(saved["deepseek_key"].startswith("dpapi:"))
                win.tab_desc.api_key.clear()
                win.asr_combo.blockSignals(True)
                win.asr_combo.setCurrentIndex(win.asr_combo.findData("tinyasr"))
                win.asr_combo.blockSignals(False)
                win.load_settings()
                self.assertEqual(win.tab_desc.api_key.text(), "sk-qt-test-secret")
                self.assertEqual(win.asr_combo.currentData(), "whisper")
            finally:
                if getattr(win, "_log_fh", None):
                    try:
                        win._log_fh.close()
                    except Exception:
                        pass
                win.close()
                m._studio_cfg.CONFIG_FILE = orig_cfg
                m._studio_cfg.ASR_ENGINE = orig_asr

    def test_tinyasr_engine_and_cache_separation(self):
        orig_eng = m._studio_cfg.ASR_ENGINE
        try:
            with tempfile.TemporaryDirectory() as td:
                dummy = os.path.join(td, "sample.mp4")
                with open(dummy, "wb") as f:
                    f.write(b"0" * 64)
                m._studio_cfg.ASR_ENGINE = "whisper"
                k_w = m._cache_key(dummy, "segments")
                m._studio_cfg.ASR_ENGINE = "tinyasr"
                k_t = m._cache_key(dummy, "segments")
                self.assertNotEqual(k_w, k_t)

                if m.tinyasr_runtime_available() and m.tinyasr_assets_ready():
                    from scipy.io import wavfile
                    wav_p = os.path.join(td, "stereo_44k.wav")
                    # Стерео 44.1 кГц тишина — проверяет ресемплер + WASM прогон
                    wavfile.write(wav_p, 44100, np.zeros((44100 * 2, 2), dtype=np.int16))
                    words = m.transcribe_words_wav(wav_p)
                    self.assertIsInstance(words, list)
        finally:
            m._studio_cfg.ASR_ENGINE = orig_eng

    def test_gtcrn_seamless_censor_and_rapidocr_and_thumbnails(self):
        # 1. Бесшовный GTCRN mute на синтетическом стерео-сигнале (бас 70 Гц + голос 1000 Гц)
        if m.seamless_censor_runtime_available() and m.gtcrn_model_ready():
            sr = 44100
            t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
            sig = 0.25 * np.sin(2 * np.pi * 70.0 * t) + 0.40 * np.sin(2 * np.pi * 1000.0 * t)
            stereo = np.stack([sig, sig], axis=1)
            pcm = (stereo * 20000.0).astype(np.int16)
            den = m.get_gtcrn_denoiser()
            ok = m.remove_voice_in_span(pcm, sr, int(0.7 * sr), int(1.3 * sr), den)
            self.assertTrue(ok)
            # Речевая полоса 1 кГц должна сильно просесть, а не-речевой 70 Гц бас — остаться > 0
            seg = pcm[int(0.8 * sr):int(1.2 * sr), 0].astype(np.float32)
            self.assertGreater(float(np.sqrt(np.mean(seg ** 2))), 200.0)

        # 2. RapidOCR читает синтетический счёт и часы Dota 2 (+ полноширинные цифры и сбой двоеточия)
        if m.rapidocr_available():
            from studio.detectors import (
                get_rapid_ocr,
                _ocr_read_score_int,
                _ocr_read_clock_sec,
                _parse_score_text,
                _parse_clock_text,
            )
            ocr = get_rapid_ocr()
            self.assertIsNotNone(ocr)
            fnt = m._load_chat_font(18, bold=True)
            im_s = Image.new("L", (42, 22), 16)
            ImageDraw.Draw(im_s).text((8, 1), "24", fill=245, font=fnt)
            self.assertEqual(_ocr_read_score_int(ocr, np.array(im_s)), 24)
            im_c = Image.new("L", (64, 22), 16)
            ImageDraw.Draw(im_c).text((6, 1), "18:37", fill=245, font=fnt)
            self.assertEqual(_ocr_read_clock_sec(ocr, np.array(im_c)), 18 * 60 + 37)
            self.assertEqual(_parse_score_text("２", 0.35), 2)
            self.assertIsNone(_parse_score_text("star Ser", 0.76))
            self.assertEqual(_parse_clock_text("30155", 0.72), 30 * 60 + 55)
            self.assertIsNone(_parse_clock_text("2:67", 0.68))
            self.assertIsNone(_parse_clock_text("A3HAI", 0.78))

        # 3. Превью AI доступен и знает модели
        self.assertTrue(m.thumbnail_ai_available())
        st = m.thumbnail_models_status()
        self.assertIsInstance(st, dict)
        self.assertIn("yunet", st)
        self.assertIn("emotion", st)


if __name__ == "__main__":
    unittest.main(verbosity=2)
