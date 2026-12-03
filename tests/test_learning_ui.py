import tempfile
import threading
import time
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk

from desktop import Desktop, FORMATS
from library import Library


class LearningPanelTests(unittest.TestCase):
    def test_panel_reports_live_progress_and_keeps_controls_visible(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.attributes("-alpha", 0)
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            docs = data / "资料"
            docs.mkdir()
            source = docs / "行程.csv"
            source.write_text("名称,地点\n" + "\n".join(f"会议{i},北京" for i in range(24)), encoding="utf8")
            release = threading.Event()

            class Encoder:
                calls = 0

                def embed(self, texts):
                    self.calls += 1
                    if self.calls == 2:
                        release.wait(4)
                    return [[1, 2] for _ in texts]

            ui = Desktop(root, Library(data / "kb.sqlite"), Encoder(), data)
            root.geometry("740x550")
            root.update()

            def widgets(parent):
                for child in parent.winfo_children():
                    yield child
                    yield from widgets(child)

            checks = [w for w in widgets(ui.learn) if isinstance(w, ttk.Checkbutton)]
            self.assertEqual(len(checks), len(FORMATS))
            self.assertTrue(all(w.winfo_ismapped() and w.winfo_height() > 10 for w in checks))
            ui.directories.insert("end", str(docs))
            ui.save()
            try:
                self.pump(root, lambda: "12 / 25" in ui.phase.get())
                self.assertEqual(ui.current_file.get(), str(source.resolve()))
                self.assertEqual(int(ui.progress_bar["value"]), 48)
                self.assertIn("0/1", ui.progress_counts.get())
                self.assertIn("已处理 0/1 份", ui.status.get())   # status bar carries the counts too
                self.assertTrue(ui.stats.get().startswith("0 份文档"))   # live: not committed yet
            finally:
                release.set()
                self.pump(root, lambda: ui.active is None)
            self.assertIn("1/1", ui.progress_counts.get())
            self.assertEqual(ui.phase.get(), "本次学习完成")
            self.assertTrue(ui.stats.get().startswith("1 份文档   ·   25 个片段"))   # updated when the file committed
            ui.rescan()
            self.pump(root, lambda: ui.active is None)
            self.assertIn("无变化 1", ui.progress_counts.get())
            self.assertEqual(int(ui.progress_bar["value"]), 100)

    def test_escape_pauses_a_running_scan_without_restarting_it(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.attributes("-alpha", 0)
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            docs = data / "资料"
            docs.mkdir()
            release = threading.Event()

            class Encoder:
                def embed(self, texts):
                    release.wait(4)
                    return [[1, 2] for _ in texts]

            ui = Desktop(root, Library(data / "kb.sqlite"), Encoder(), data)
            root.update()
            (docs / "说明.txt").write_text("第一条说明", encoding="utf8")
            ui.directories.insert("end", str(docs))
            ui.save()
            try:
                self.pump(root, lambda: ui.active == "scan")
                ui._cancel()                       # what Escape triggers
                self.assertFalse(ui.scan_pending)  # stays paused until F5 or the next periodic check
            finally:
                release.set()
                self.pump(root, lambda: ui.active is None)
            self.assertIn("已暂停", ui.phase.get())
            self.assertIn("F5", ui.status.get())
            self.assertEqual(ui.library.stats()["files"], 0)   # the interrupted file was not committed
            self.assertEqual(str(ui.progress_bar["mode"]), "determinate")

    def test_progress_panel_shows_remaining_time_once_a_pace_exists(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.attributes("-alpha", 0)
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            ui = Desktop(root, Library(data / "kb.sqlite"), None, data)
            ui.scan_started = time.monotonic() - 20          # pretend 20 s have elapsed
            ui._learning_progress(dict(phase="parse", path="a.md", total=10, done=0, indexed=0, unchanged=0,
                                       failed=0, removed=0, parts_done=3))
            self.assertIsNone(ui.eta_seconds)                  # no pace yet: no guess
            ui._learning_progress(dict(phase="encode", path="a.md", total=10, done=5, indexed=5, unchanged=0,
                                       failed=0, removed=0, parts_done=0, parts_total=4))
            ui._update_elapsed()
            self.assertIn("预计剩余 00:20", ui.elapsed.get())   # 5 files in 20 s → 5 more files ≈ 20 s
            self.assertIn("50%", ui.progress_counts.get())
            ui._finish_clock()
            self.assertIn("已用", ui.elapsed.get())
            self.assertNotIn("预计剩余", ui.elapsed.get())
            self.assertEqual(ui._stats_text({"files": 1231, "chunks": 1146839, "size": 7553703936}),
                             "1,231 份文档   ·   1,146,839 个片段   ·   7.0 GB")

    def pump(self, root, finished):
        deadline = time.monotonic() + 5
        while not finished() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        self.assertTrue(finished(), "未收到预期的学习进度")
