"""Windows desktop entry point."""

import argparse
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

from inference import Models


def _dpi_aware():
    """Declare DPI awareness before Tk starts so text is sharp on scaled displays."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
    except (AttributeError, OSError):
        pass  # Windows 8 or policy-blocked: Tk keeps its default scaling


@contextmanager
def single_writer(data_dir):
    """An OS lock is released on process exit, including a crash."""
    import msvcrt
    with (data_dir / "session.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("该知识库已在另一个窗口打开。请使用已打开的窗口。") from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    _dpi_aware()
    parser = argparse.ArgumentParser(description="本地文档知识库")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA",
                        Path.home())) / "LearnEvery")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with single_writer(args.data_dir):
        from desktop import run
        from library import Library
        from memory import Memory
        library = Library(args.data_dir / "library.sqlite3")
        memory = Memory(args.data_dir / "memory.sqlite3")
        models = Models(Path(__file__).resolve().parent, args.data_dir)
        try:
            run(library, models, args.data_dir, memory)
        finally:
            models.close()
            memory.close()
            library.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        window = tk.Tk()
        window.withdraw()
        messagebox.showerror("知识库启动失败", str(error), parent=window)
        window.destroy()
        raise
