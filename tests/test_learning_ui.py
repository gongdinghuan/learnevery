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
                self.assertEqual(ui.current_file.get(), str(source))
                self.assertEqual(int(ui.progress_bar["value"]), 48)
                self.assertIn("0/1", ui.progress_counts.get())
            finally:
                release.set()
                self.pump(root, lambda: ui.active is None)
            self.assertIn("1/1", ui.progress_counts.get())
            self.assertEqual(ui.phase.get(), "本次学习完成")
            ui.rescan()
            self.pump(root, lambda: ui.active is None)
            self.assertIn("无变化 1", ui.progress_counts.get())
            self.assertEqual(int(ui.progress_bar["value"]), 100)

    def pump(self, root, finished):
        deadline = time.monotonic() + 5
        while not finished() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        self.assertTrue(finished(), "未收到预期的学习进度")
