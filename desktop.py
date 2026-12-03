"""Portable, local-only Tk desktop interface."""

import json
import os
import queue
import re
import tempfile
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from agent import AgenticRAG
from tasks import TaskRunner


FORMATS = (".pdf", ".docx", ".xlsx", ".pptx", ".md", ".txt", ".csv")
INTERVAL_MS = 5 * 60 * 1000
POLL_ACTIVE_MS = 100   # UI tick while a task runs: progress, clocks, busy dot
POLL_IDLE_MS = 250     # nothing to animate when idle
SCALE = 1.0            # pixels per design pixel; set from the screen DPI (1.0 at 100 %)
FONT = "Microsoft YaHei UI"
INK = "#192d31"
MUTED = "#52696b"
PAPER = "#f6f8f6"
WHITE = "#ffffff"
TEAL = "#12665e"
EDGE = "#c4d1cd"
PALE = "#8fc3bb"


def px(value):
    return round(value * SCALE)


def _same_path(value):
    return os.path.normcase(os.path.abspath(value))


def _in_scope(path, roots, extensions):
    candidate = Path(path)
    if candidate.suffix.lower() not in extensions:
        return False
    try:
        target = candidate.resolve(strict=True)
        return target.is_file() and any(target.is_relative_to(root) for root in roots)
    except (OSError, RuntimeError):
        return False


def _load_settings(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], list(FORMATS), False
    if not isinstance(data, dict):
        raise ValueError("设置文件的格式有误。")
    roots, extensions = data.get("roots"), data.get("extensions")
    if not isinstance(roots, list) or not all(isinstance(p, str) and Path(p).is_absolute() for p in roots):
        raise ValueError("设置文件中的目录列表有误。")
    if not isinstance(extensions, list) or not all(ext in FORMATS for ext in extensions):
        raise ValueError("设置文件中的文档格式有误。")
    return list(dict.fromkeys(roots)), list(dict.fromkeys(extensions)), True


def _save_settings(path, roots, extensions):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"roots": roots, "extensions": extensions}, indent=2, ensure_ascii=False)
    output = tempfile.NamedTemporaryFile(dir=path.parent, prefix="settings-", suffix=".tmp",
                                         encoding="utf-8", mode="w", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(payload + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _text(parent, *, rows, size=10, background=WHITE):
    frame = ttk.Frame(parent)
    widget = tk.Text(frame, height=rows, width=1, wrap="word", relief="flat",
                     background=background, foreground=INK, font=(FONT, size),
                     spacing1=3, spacing3=4, padx=px(10), pady=px(8), state="disabled",
                     highlightthickness=1, highlightbackground=EDGE, highlightcolor=TEAL, insertbackground=INK)
    scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
    widget.configure(yscrollcommand=scroll.set)
    widget.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    return frame, widget


def _list(parent, rows, multiple=False, horizontal=False):
    frame = ttk.Frame(parent)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    widget = tk.Listbox(frame, height=rows, width=1, activestyle="none", exportselection=False,
                        selectmode="extended" if multiple else "browse", font=(FONT, 10),
                        foreground=INK, background=WHITE, selectforeground=INK,
                        selectbackground="#cee8dd", borderwidth=0, highlightthickness=1,
                        highlightbackground=EDGE, highlightcolor=TEAL)
    widget.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
    scroll.grid(row=0, column=1, sticky="ns")
    widget.configure(yscrollcommand=scroll.set)
    if horizontal:
        across = ttk.Scrollbar(frame, orient="horizontal", command=widget.xview)
        across.grid(row=1, column=0, sticky="ew")
        widget.configure(xscrollcommand=across.set)
    return frame, widget


def _write(widget, text):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


def _append(widget, text):
    """Append to a read-only text widget."""
    widget.configure(state="normal")
    widget.insert("end", text + "\n")
    widget.see("end")
    widget.configure(state="disabled")


class Desktop:
    def __init__(self, root, library, models, data_dir, memory=None):
        self.root, self.library, self.models = root, library, models
        self.memory = memory
        self.config_path = Path(data_dir) / "settings.json"
        self.events = queue.Queue()
        self.progress_lock = threading.Lock()
        self.latest_progress = None
        self.scan_started = None
        self.answer_started = None
        self.eta_seconds = None
        self.index_size = 0
        self.aborted = None
        self.ticks = 0
        self.last_progress = ""
        self.conversation_id = None
        self.analysis_mode = False
        self.current_task = None
        self.stopping = threading.Event()
        self.cancel = threading.Event()
        self.revision = 0
        self.active = None
        self.next_question = None
        self.hits = []
        self.details = ""
        config_error = ""
        try:
            self.roots, self.extensions, self.configured = _load_settings(self.config_path)
        except (ValueError, OSError) as exc:
            self.roots, self.extensions, self.configured = [], list(FORMATS), False
            config_error = f"读取设置失败，请重新选择学习目录并保存。\n{exc}"
        self.scan_pending = self.configured

        self._layout()
        self._shortcuts()
        self._clear_evidence("提问后，可以在这里查看回答和引用。")
        if not self.roots:
            self.tabs.select(self.learn)
        self.status.set("请选择学习目录，然后保存。" if not self.roots else "正在准备知识库…")
        self._refresh_stats()
        self._start_index_build()
        self._new_conversation()
        self._refresh_memory()
        self._refresh_tasks()
        if config_error:
            self._status_detail("读取设置失败", config_error)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, self._poll)
        self.root.after(INTERVAL_MS, self._periodic)

    def _start_index_build(self):
        revision = self.revision
        def report(done, total):
            self.events.put(("progress", revision, f"正在后台构建向量索引 {done / max(1, total):.0%} · 期间可以正常提问"))
        def finished(error):
            self.events.put(("progress", revision, "向量索引构建失败，将使用精确检索。详情见状态。" if error
                             else "向量索引已就绪。"))
            if error:
                self.details = f"向量索引构建失败\n\n{error}"
        if self.library.build_index(report, finished):
            self.status.set("首次处理大型知识库：正在后台构建向量索引，期间可以正常提问。")

    def _layout(self):
        global SCALE
        root = self.root
        SCALE = root.winfo_fpixels("1i") / 96.0   # fonts are in points and scale by themselves
        root.title("LearnEvery · 本地知识库")
        width = min(px(1080), root.winfo_screenwidth() - 30)
        height = min(px(760), root.winfo_screenheight() - 85)
        left = max(0, (root.winfo_screenwidth() - width) // 2)
        top = max(0, (root.winfo_screenheight() - height) // 2 - 20)
        root.geometry(f"{width}x{height}+{left}+{top}")
        root.minsize(min(width, px(740)), min(height, px(550)))
        root.configure(background=PAPER)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), foreground=INK, background=PAPER)
        style.configure("TButton", padding=(px(12), px(6)), background="#eef3f0", bordercolor=EDGE,
                        lightcolor=EDGE, darkcolor=EDGE, focuscolor=WHITE)
        style.map("TButton", background=[("disabled", "#e4eae6"), ("active", "#dfe9e3")],
                  foreground=[("disabled", MUTED)], bordercolor=[("active", TEAL)])
        style.configure("Accent.TButton", foreground=WHITE, background=TEAL, bordercolor=TEAL,
                        focuscolor=WHITE, lightcolor=TEAL, darkcolor=TEAL, padding=(px(16), px(7)))
        style.map("Accent.TButton", background=[("disabled", "#809793"), ("active", "#0d504b")])
        style.configure("Title.TLabel", font=(FONT, 17, "bold"))
        style.configure("Section.TLabel", font=(FONT, 11, "bold"))
        style.configure("Hint.TLabel", font=(FONT, 9), foreground=MUTED)
        style.configure("TNotebook", borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", padding=(px(18), px(7)), font=(FONT, 10, "bold"))
        style.map("TNotebook.Tab", foreground=[("selected", TEAL)], background=[("selected", WHITE)])
        style.configure("TEntry", padding=px(6), fieldbackground=WHITE, bordercolor=EDGE,
                        lightcolor=EDGE, darkcolor=EDGE, insertcolor=INK)
        style.map("TEntry", bordercolor=[("focus", TEAL)], lightcolor=[("focus", TEAL)],
                  darkcolor=[("focus", TEAL)])
        style.configure("Horizontal.TProgressbar", troughcolor=EDGE, background=TEAL,
                        bordercolor=EDGE, lightcolor=TEAL, darkcolor=TEAL, thickness=px(8))
        style.configure("TLabelframe", bordercolor=EDGE, relief="solid")

        bar = tk.Frame(root, background="#173d3b", padx=px(20), pady=px(10))
        bar.pack(fill="x")
        tk.Label(bar, text="LearnEvery", font=("Segoe UI", 18, "bold"), background="#173d3b",
                 foreground=WHITE).pack(side="left")
        tk.Label(bar, text="本地知识库", font=(FONT, 11), foreground="#d2e6df",
                 background="#173d3b", padx=px(12)).pack(side="left")
        self.stats = tk.StringVar()
        tk.Label(bar, textvariable=self.stats, font=(FONT, 9), foreground="#d2e6df",
                 background="#173d3b").pack(side="right")

        footer = ttk.Frame(root, padding=(px(14), px(6)))
        footer.pack(side="bottom", fill="x")
        self.status = tk.StringVar()
        self.dot = tk.Label(footer, text="●", font=(FONT, 8), foreground=EDGE, background=PAPER)
        self.dot.pack(side="left", padx=(0, px(6)))
        self.detail_button = ttk.Button(footer, text="查看状态", command=self._show_details)
        self.detail_button.pack(side="right")
        ttk.Label(footer, textvariable=self.status, style="Hint.TLabel", anchor="w").pack(
            side="left", fill="x", expand=True)

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(side="top", fill="both", expand=True, padx=px(14), pady=(px(12), 0))
        self.qa = ttk.Frame(self.tabs, padding=(px(15), px(12)))
        self.learn = ttk.Frame(self.tabs, padding=(px(15), px(12)))
        self.memory_page = ttk.Frame(self.tabs, padding=(px(15), px(12)))
        self.tasks_page = ttk.Frame(self.tabs, padding=(px(15), px(12)))
        self.tabs.add(self.qa, text="对话")
        self.tabs.add(self.learn, text="学习我的电脑")
        self.tabs.add(self.memory_page, text="长期记忆")
        self.tabs.add(self.tasks_page, text="长程任务")
        self._questions_layout()
        self._learning_layout()
        self._memory_layout()
        self._tasks_layout()

    def _shortcuts(self):
        bindings = {"<Control-Return>": self.ask, "<Control-l>": lambda event: self.question.focus_set(),
                    "<Control-1>": lambda event: self.tabs.select(self.qa),
                    "<Control-2>": lambda event: self.tabs.select(self.learn),
                    "<Control-3>": lambda event: self.tabs.select(self.memory_page),
                    "<Control-4>": lambda event: self.tabs.select(self.tasks_page),
                    "<Control-n>": lambda event: self._new_conversation(),
                    "<F5>": lambda event: self.rescan(), "<Escape>": lambda event: self._cancel()}
        for sequence, handler in bindings.items():
            self.root.bind_all(sequence, handler)

    def _questions_layout(self):
        page = self.qa
        page.columnconfigure(0, weight=1)
        page.rowconfigure(3, weight=1)
        heading = ttk.Frame(page)
        heading.grid(row=0, column=0, sticky="ew")
        ttk.Label(heading, text="对话", style="Title.TLabel").pack(side="left")
        self.conversation_title = tk.StringVar(value="新对话")
        ttk.Label(heading, textvariable=self.conversation_title, style="Hint.TLabel").pack(side="left", padx=(px(12), 0))
        self.answer_clock = tk.StringVar()
        ttk.Label(heading, textvariable=self.answer_clock, style="Hint.TLabel").pack(side="right", pady=(8, 0))

        composer = ttk.Frame(page)
        composer.grid(row=1, column=0, sticky="ew", pady=(px(8), px(6)))
        self.question = ttk.Entry(composer, font=(FONT, 12))
        self.question.pack(side="left", fill="both", expand=True, padx=(0, px(8)))
        self.question.bind("<Return>", lambda event: self.ask())
        self.ask_button = ttk.Button(composer, text="提问", style="Accent.TButton", command=self.ask)
        self.ask_button.pack(side="right")
        self.analyze_button = ttk.Button(composer, text="分析", command=self.ask_analysis)
        self.analyze_button.pack(side="right", padx=(0, px(6)))
        ttk.Label(page, text="回车提问 · 分析按钮做带依据的分析 · Ctrl+N 新对话 · Ctrl+1~4 切换页面 · F5 重新扫描 · Esc 取消",
                  style="Hint.TLabel").grid(row=2, column=0, sticky="w", pady=(0, px(8)))

        body = ttk.Frame(page)
        body.grid(row=3, column=0, sticky="nsew")
        body.columnconfigure(0, weight=2, uniform="panes")
        body.columnconfigure(1, weight=5, uniform="panes")
        body.columnconfigure(2, weight=3, uniform="panes")
        body.rowconfigure(0, weight=1)

        sessions = ttk.Frame(body)
        sessions.grid(row=0, column=0, sticky="nsew", padx=(0, px(9)))
        right = ttk.Frame(body)
        right.grid(row=0, column=2, sticky="nsew", padx=(px(9), 0))
        middle = ttk.Frame(body)
        middle.grid(row=0, column=1, sticky="nsew", padx=(0, px(9)))

        session_head = ttk.Frame(sessions)
        session_head.pack(fill="x", pady=(0, px(5)))
        ttk.Label(session_head, text="会话", style="Section.TLabel").pack(side="left")
        ttk.Button(session_head, text="新建", command=self._new_conversation).pack(side="right")
        session_frame, self.sessions_list = _list(sessions, 6, multiple=False)
        session_frame.pack(fill="both", expand=True)
        self.sessions_list.bind("<<ListboxSelect>>", lambda event: self._load_conversation())
        ttk.Button(sessions, text="删除会话", command=self._delete_conversation).pack(fill="x", pady=(px(6), 0))

        ttk.Label(middle, text="对话记录", style="Section.TLabel").pack(anchor="w", pady=(0, px(5)))
        chat_frame, self.chat = _text(middle, rows=12, size=11)
        chat_frame.pack(fill="both", expand=True)
        trail_frame = ttk.LabelFrame(middle, text="最近一次检索过程", padding=(px(8), px(4)))
        trail_frame.pack(fill="both", expand=True, pady=(px(9), 0))
        trail_box, self.trail_widget = _text(trail_frame, rows=4, size=9, background=PAPER)
        trail_box.pack(fill="both", expand=True)

        ttk.Label(right, text="引用原文", style="Section.TLabel").pack(anchor="w", pady=(0, px(5)))
        source_frame, self.sources = _list(right, 4)
        source_frame.pack(fill="x")
        self.sources.bind("<<ListboxSelect>>", lambda event: self._show_source())
        self.sources.bind("<Double-Button-1>", lambda event: self._open_source())
        location_row = ttk.Frame(right)
        location_row.pack(fill="x", pady=(px(9), px(3)))
        ttk.Label(location_row, text="原文位置", style="Section.TLabel").pack(side="left")
        self.open_button = ttk.Button(location_row, text="打开原文件", command=self._open_source)
        self.open_button.pack(side="right")
        self.source_path = tk.StringVar()
        ttk.Entry(right, textvariable=self.source_path, state="readonly").pack(fill="x")
        self.location = tk.StringVar()
        ttk.Label(right, textvariable=self.location, style="Hint.TLabel", anchor="w").pack(fill="x", pady=px(3))
        excerpt_frame, self.excerpt = _text(right, rows=4)
        excerpt_frame.pack(fill="both", expand=True)

    def _learning_layout(self):
        page = self.learn
        ttk.Label(page, text="学习范围", style="Title.TLabel").pack(anchor="w")
        ttk.Label(page, text="保存后扫描所选目录及其子目录。窗口打开期间，每 5 分钟检查一次更新。",
                  style="Hint.TLabel").pack(anchor="w", pady=(px(3), px(9)))
        # Pack the action row first so it remains visible on shorter screens.
        actions = ttk.Frame(page)
        actions.pack(side="bottom", fill="x", pady=(px(9), 0))
        ttk.Button(actions, text="保存并学习", style="Accent.TButton", command=self.save).pack(side="left")
        ttk.Button(actions, text="立即重新扫描", command=self.rescan).pack(side="left", padx=px(7))
        ttk.Button(actions, text="前往问答", command=self._go_to_questions).pack(side="right")

        monitor = ttk.LabelFrame(page, text="学习进度", padding=(px(10), px(6)))
        monitor.pack(side="bottom", fill="x", pady=(px(6), 0))
        monitor.columnconfigure(0, weight=1)
        self.phase = tk.StringVar(value="等待学习")
        self.elapsed = tk.StringVar()
        self.progress_counts = tk.StringVar(value="保存学习范围后开始扫描。")
        self.current_file = tk.StringVar()
        ttk.Label(monitor, textvariable=self.phase, style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(monitor, textvariable=self.elapsed, style="Hint.TLabel").grid(row=0, column=1, sticky="e")
        self.progress_bar = ttk.Progressbar(monitor, maximum=100)
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(px(4), px(3)))
        ttk.Label(monitor, textvariable=self.progress_counts, style="Hint.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w")
        ttk.Entry(monitor, textvariable=self.current_file, state="readonly").grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(px(3), 0))
        self.pulsing = False

        selection = ttk.Frame(page)
        selection.pack(fill="both", expand=True)
        selection.columnconfigure(0, weight=1)
        selection.rowconfigure(0, weight=1)
        folders = ttk.Frame(selection)
        folders.grid(row=0, column=0, sticky="nsew", padx=(0, px(12)))
        formats = ttk.Frame(selection)
        formats.grid(row=0, column=1, sticky="nw")
        controls = ttk.Frame(folders)
        controls.pack(fill="x")
        ttk.Label(controls, text="学习目录", style="Section.TLabel").pack(side="left")
        ttk.Button(controls, text="移除所选", command=self._remove_roots).pack(side="right")
        ttk.Button(controls, text="添加目录…", command=self._add_root).pack(side="right", padx=px(6))
        dirs_frame, self.directories = _list(folders, 4, multiple=True, horizontal=True)
        dirs_frame.pack(fill="both", expand=True, pady=(px(4), px(8)))
        for path in self.roots:
            self.directories.insert("end", path)
        ttk.Label(formats, text="文档格式", style="Section.TLabel").pack(anchor="w")
        checks = ttk.Frame(formats)
        checks.pack(fill="x", pady=(px(3), px(4)))
        self.choices = {}
        for i, ext in enumerate(FORMATS):
            self.choices[ext] = tk.BooleanVar(value=ext in self.extensions)
            ttk.Checkbutton(checks, text=ext[1:].upper(), variable=self.choices[ext],
                            command=self._dirty).grid(row=i // 3, column=i % 3, sticky="w", padx=(0, px(5)))

    def _go_to_questions(self):
        self.tabs.select(self.qa)
        self.question.focus_set()

    def _memory_layout(self):
        page = self.memory_page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        head = ttk.Frame(page)
        head.pack(fill="x", pady=(0, px(8)))
        ttk.Label(head, text="长期记忆", style="Title.TLabel").pack(side="left")
        self.memory_count = tk.StringVar()
        ttk.Label(head, textvariable=self.memory_count, style="Hint.TLabel").pack(side="left", padx=(px(12), 0))
        ttk.Button(head, text="刷新", command=self._refresh_memory).pack(side="right")
        ttk.Button(head, text="全部清除", command=self._clear_memory).pack(side="right", padx=(0, px(6)))
        frame, self.memory_list = _text(page, rows=14, size=10)
        frame.pack(fill="both", expand=True)
        ttk.Label(page, text="记忆来自已通过引文校验的结论，每条都保留来源文件与位置；回答时会被一并交给模型作为上下文。",
                  style="Hint.TLabel").pack(anchor="w", pady=(px(8), 0))

    def _tasks_layout(self):
        page = self.tasks_page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(2, weight=1)
        head = ttk.Frame(page)
        head.pack(fill="x", pady=(0, px(8)))
        ttk.Label(head, text="长程任务", style="Title.TLabel").pack(side="left")
        self.task_status = tk.StringVar()
        ttk.Label(head, textvariable=self.task_status, style="Hint.TLabel").pack(side="left", padx=(px(12), 0))
        ttk.Button(head, text="刷新", command=self._refresh_tasks).pack(side="right")

        goal_row = ttk.Frame(page)
        goal_row.pack(fill="x", pady=(0, px(8)))
        ttk.Label(goal_row, text="任务目标", style="Section.TLabel").pack(side="left", padx=(0, px(8)))
        self.task_goal = ttk.Entry(goal_row, font=(FONT, 11))
        self.task_goal.pack(side="left", fill="both", expand=True, padx=(0, px(8)))
        ttk.Button(goal_row, text="创建并执行", style="Accent.TButton", command=self._create_task).pack(side="right")

        body = ttk.Frame(page)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3, uniform="panes")
        body.columnconfigure(1, weight=5, uniform="panes")
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, px(9)))
        right.grid(row=0, column=1, sticky="nsew", padx=(px(9), 0))
        ttk.Label(left, text="任务列表", style="Section.TLabel").pack(anchor="w", pady=(0, px(5)))
        task_frame, self.task_list = _list(left, 8, multiple=False)
        task_frame.pack(fill="both", expand=True)
        self.task_list.bind("<<ListboxSelect>>", lambda event: self._show_task())
        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=(px(8), 0))
        ttk.Button(buttons, text="继续执行", command=self._resume_task).pack(side="left")
        ttk.Button(buttons, text="删除任务", command=self._delete_task).pack(side="left", padx=px(7))
        ttk.Label(right, text="任务报告", style="Section.TLabel").pack(anchor="w", pady=(0, px(5)))
        report_frame, self.task_report = _text(right, rows=12, size=10)
        report_frame.pack(fill="both", expand=True)
        ttk.Label(right, text="任务的每一步都会保存进度，关闭窗口后可以继续执行。",
                  style="Hint.TLabel").pack(anchor="w", pady=(px(6), 0))

    def _learning_progress(self, event):
        phase = event["phase"]
        discovering = phase == "discover"
        if discovering != self.pulsing:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="indeterminate" if discovering else "determinate")
            if discovering:
                self.progress_bar.start(65)
            self.pulsing = discovering
        self.current_file.set(event.get("path", ""))
        stages = {"discover": "正在扫描目录", "parse": "正在解析文档", "encode": "正在生成或复用向量",
                  "write": "正在写入索引", "reconcile": "正在核对已移除的文件",
                  "complete": "本次学习完成", "paused": "学习已暂停", "error": "学习中断"}
        title = stages[phase]
        if phase == "complete" and event.get("errors"):
            title = "本次学习结束，有异常 · 点击「查看状态」"
        if phase == "parse":
            title += f" · 已读取 {event['parts_done']} 个片段"
        if phase == "encode":
            title += f" · 当前文件 {event['parts_done']} / {event['parts_total']} 个片段"
        self.phase.set(title)
        if "files" in event:   # live document / chunk counts in the header while learning
            self.stats.set(self._stats_text({**event, "size": self.index_size}))
        if discovering:
            self.progress_counts.set(f"已发现 {event['found']} 份文档 · 已识别无变化 {event['unchanged']} 份")
        elif event.get("total") is not None:
            total = event["total"]
            done = event.get("done", event["indexed"] + event["unchanged"] + event["failed"])
            fraction = event["parts_done"] / event["parts_total"] if phase == "encode" else 0
            pct = min(99, int(100 * (done + fraction) / max(1, total)))
            if phase == "complete":
                pct = 100 if total else 0
            self.progress_bar.configure(value=pct)
            label = f"{pct}% · 已处理 {done}/{total} 份" if total else "未找到匹配文档"
            self.progress_counts.set(f"{label}   已学习 {event['indexed']}   无变化 {event['unchanged']}"
                                     f"   失败 {event['failed']}   移除 {event['removed']}")
            # Remaining time from the observed pace; only meaningful once some files are done.
            self.eta_seconds = None
            if phase in {"parse", "encode", "write"} and done + fraction >= 0.5 and self.scan_started is not None:
                spent = time.monotonic() - self.scan_started
                self.eta_seconds = max(0, spent * (total - done - fraction) / (done + fraction))
            if phase in {"parse", "encode", "write"}:
                title += f" · 已处理 {done}/{total} 份"
        if phase in {"parse", "encode", "write"}:
            self.status.set(f"{title} · {Path(event['path']).name}")

    def _update_elapsed(self):
        if self.scan_started is not None:
            seconds = int(time.monotonic() - self.scan_started)
            text = f"已用 {seconds // 60:02d}:{seconds % 60:02d}"
            if self.eta_seconds is not None:
                remaining = int(self.eta_seconds)
                text += f" · 预计剩余 {remaining // 60:02d}:{remaining % 60:02d}"
            self.elapsed.set(text)

    def _finish_clock(self):
        self.eta_seconds = None
        self._update_elapsed()            # final "已用" without a remaining-time guess
        self.scan_started = None
        if self.pulsing:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate")
            self.pulsing = False

    def _add_root(self):
        selected = filedialog.askdirectory(parent=self.root, title="选择用于学习的目录", mustexist=True)
        if selected:
            path = str(Path(selected))
            if _same_path(path) not in {_same_path(p) for p in self.directories.get(0, "end")}:
                self.directories.insert("end", path)
                self.directories.see("end")
                self._dirty()

    def _remove_roots(self):
        selected = self.directories.curselection()
        for index in reversed(selected):
            self.directories.delete(index)
        if selected:
            self._dirty()

    def _dirty(self):
        self.status.set("学习范围有修改，点击“保存并学习”后生效。")

    def save(self):
        roots = list(self.directories.get(0, "end"))
        extensions = [ext for ext, enabled in self.choices.items() if enabled.get()]
        try:
            _save_settings(self.config_path, roots, extensions)
        except OSError as exc:
            self._status_detail("保存失败", f"请检查数据目录的写入权限。\n{exc}")
            return
        self.roots, self.extensions, self.configured = roots, extensions, True
        self.revision += 1
        self.cancel.set()
        self.next_question = None
        self.scan_pending = True
        self._clear_evidence("学习范围已保存，可以重新提问。")
        self.status.set("设置已保存，正在准备扫描…")
        self._dispatch()

    def rescan(self):
        if not self.configured:
            self.status.set("请先保存学习范围。")
            return
        if self.active == "scan" and not self.cancel.is_set():
            self.status.set("正在扫描已保存的学习范围…")
            return
        self.scan_pending = True
        self.status.set("已安排重新扫描。")
        self._dispatch()

    def _periodic(self):
        if self.configured and self.active != "scan":
            self.scan_pending = True
            self._dispatch()
        self.root.after(INTERVAL_MS, self._periodic)

    def ask(self):
        self.analysis_mode = False
        self._ask_common()

    def ask_analysis(self):
        """Answer with an analysis (conclusion plus supporting quotes), not a lookup."""
        self.analysis_mode = True
        self._ask_common()

    def _ask_common(self):
        question = self.question.get().strip()
        if self.active == "ask" or self.next_question is not None:
            return
        if not question:
            self.question.focus_set()
            self.status.set("请输入想在文档中查找的问题。")
            return
        if not self.roots or not self.extensions:
            self.tabs.select(self.learn)
            self.status.set("请先选择学习目录及文档格式，然后保存。")
            return
        self.next_question = question
        self.ask_button.state(["disabled"])
        self.analyze_button.state(["disabled"])
        if self.conversation_id is None:
            self._new_conversation()
        self._append_chat("你", question)
        self.question.delete(0, "end")
        self._clear_evidence("正在查询本地知识库…")
        if self.active == "scan":
            self.cancel.set()
            self.scan_pending = True
            self.phase.set("正在暂停学习，随后处理提问")
            self.status.set("正在暂停扫描，随后处理问题…")
        self._dispatch()

    # ---- conversations ----------------------------------------------------

    def _new_conversation(self):
        if self.memory is None:
            return
        self.conversation_id = self.memory.start_conversation()
        self.conversation_title.set("新对话")
        _write(self.chat, "")
        self._refresh_sessions()
        self._clear_evidence("提问后，可以在这里查看回答和引用。")

    def _refresh_sessions(self):
        if self.memory is None:
            return
        self.sessions_list.delete(0, "end")
        for row in self.memory.conversations():
            self.sessions_list.insert("end", f"{row['title']}（{row['messages']}）")
            if row["id"] == self.conversation_id:
                index = self.sessions_list.size() - 1
                self.sessions_list.selection_set(index)
                self.sessions_list.see(index)
                self.conversation_title.set(row["title"])

    def _load_conversation(self):
        selected = self.sessions_list.curselection()
        if not selected or self.memory is None:
            return
        rows = self.memory.conversations()
        index = selected[0]
        if index >= len(rows):
            return
        self.conversation_id = rows[index]["id"]
        self.conversation_title.set(rows[index]["title"])
        _write(self.chat, "")
        for message in self.memory.messages(self.conversation_id):
            self._append_chat("你" if message["role"] == "user" else "助手", message["content"])

    def _delete_conversation(self):
        if self.memory is None or self.conversation_id is None:
            return
        self.memory.delete_conversation(self.conversation_id)
        self._new_conversation()
        self.status.set("会话已删除。")

    def _append_chat(self, role, text, citations=None):
        """Append a turn to the conversation view; citation numbers become clickable."""
        widget = self.chat
        widget.configure(state="normal")
        if widget.index("end-1c").split(".")[0] != "1.0":
            widget.insert("end", "\n")
        start = widget.index("end-1c")
        widget.insert("end", f"{role}：")
        if role == "助手":
            # Tag the citation numbers of this answer so they can be clicked.
            offset = len(f"{role}：")
            for match in re.finditer(r"\[(\d+)\]", text):
                index = int(match[1]) - 1
                if not 0 <= index < len(self.hits):
                    continue
                tag = f"source_{index}_{len(self.hits)}"
                begin = f"{start}+{offset + match.start()}c"
                end = f"{start}+{offset + match.end()}c"
                widget.tag_add(tag, begin, end)
                widget.tag_configure(tag, foreground=TEAL, underline=True)
                widget.tag_bind(tag, "<Button-1>",
                               lambda event, i=index: self._choose_source(i))
        widget.insert("end", f"{text}\n")
        widget.see("end")
        widget.configure(state="disabled")

    def _dispatch(self):
        if self.active or self.stopping.is_set():
            return
        revision = self.revision
        roots, extensions = self.roots.copy(), self.extensions.copy()
        cancel = self.cancel = threading.Event()
        if self.next_question:
            work, question = "ask", self.next_question
            self.next_question = None
            self.ask_button.state(["disabled"])
            self.analyze_button.state(["disabled"])
            self.status.set("正在检索文档…")
            self.answer_started = time.monotonic()
        elif self.scan_pending:
            work, question = "scan", None
            self.scan_pending = False
            self.status.set("正在检查文档更新…")
            self.scan_started = time.monotonic()
            self.eta_seconds = None
            self._learning_progress(dict(phase="discover", found=0, unchanged=0))
        else:
            self.ask_button.state(["!disabled"])
            self.analyze_button.state(["!disabled"])
            return
        self.active = work

        def run_task():
            def progress(message):
                if not cancel.is_set() and work == "ask":
                    self.events.put(("progress", revision, str(message)))

            def scan_progress(snapshot):
                # Keep the newest measurement. Thousands of files must not queue
                # thousands of widget updates behind a slow UI thread.
                with self.progress_lock:
                    self.latest_progress = (cancel, snapshot)

            try:
                if work == "scan":
                    result = self.library.sync(roots, extensions, embed=self.models.embed,
                                               progress=progress, cancelled=cancel.is_set,
                                               on_progress=scan_progress)
                else:
                    result = self._query(question, roots, extensions, cancel, progress)
                self.events.put(("done", revision, result))
            except Exception as exc:
                self.events.put(("error", revision, str(exc) or type(exc).__name__))

        threading.Thread(target=run_task, name=f"LearnEvery-{work}", daemon=True).start()

    def _query(self, question, roots, extensions, cancel, progress):
        """Run the agentic retrieval graph and return (answer, hits, trail)."""
        if not self.library.stats().get("chunks"):
            return "知识库中还没有可检索的内容。请在“学习我的电脑”中查看扫描状态。", [], ""
        scope = [Path(root).resolve() for root in roots]
        context = self.memory.recent_context(self.conversation_id) if self.memory else []
        agent = AgenticRAG(self.library, self.models, memory=self.memory, progress=progress,
                           cancelled=cancel.is_set)
        agent.context = context
        agent.analysis = self.analysis_mode
        result = agent.run(question)
        if cancel.is_set():
            return "", [], ""
        if result.error:
            return f"提问失败：{result.error}", [], result.summary()
        hits = [hit for hit in result.hits if _in_scope(hit["path"], scope, extensions)]
        return result.answer, hits, result.summary()
    def _cancel(self):
        """Escape: pause the running scan, or drop the question being answered."""
        if self.active == "scan" and not self.cancel.is_set():
            self.aborted = "scan"
            self.cancel.set()
            self.scan_pending = False
            self.phase.set("正在暂停学习…")
            self.status.set("正在暂停学习，按 F5 可继续。")
        elif self.active == "ask" and not self.cancel.is_set():
            self.aborted = "ask"
            self.cancel.set()
            self.answer_clock.set("正在取消…")
            getattr(self.models, "abort", lambda: None)()  # a generation in flight would otherwise run on

    def _poll(self):
        with self.progress_lock:
            latest, self.latest_progress = self.latest_progress, None
        self.ticks += 1
        if self.active == "scan":
            self._update_elapsed()
            if latest and latest[0] is self.cancel and not self.cancel.is_set():
                self._learning_progress(latest[1])
        elif self.active == "ask" and self.answer_started is not None:
            self.answer_clock.set(f"查询中 · {time.monotonic() - self.answer_started:.0f} 秒")
        self.dot.configure(foreground=(TEAL if self.ticks // 4 % 2 else PALE) if self.active else EDGE)
        while True:
            try:
                event, revision, result = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "progress":
                if revision == self.revision:
                    message = str(result).replace("\n", " ")[:130]
                    # The agent reports every step; only the newest one is worth showing.
                    if message != self.last_progress:
                        self.last_progress = message
                        self.status.set(message)
                continue
            current = revision == self.revision and not self.cancel.is_set()
            work, self.active = self.active, None
            aborted, self.aborted = self.aborted, None
            if work == "scan":
                self._finish_clock()
                if aborted == "scan":
                    self.phase.set("学习已暂停 · 按 F5 继续")
                    self.status.set("学习已暂停。按 F5 立即继续，或等待下一次定时检查。")
                elif not current:
                    self.phase.set("学习已暂停" if self.next_question else "正在切换学习范围")
            elif work == "task" and event == "task-done":
                task_id, report = result
                self._refresh_tasks()
                _write(self.task_report, report if isinstance(report, str) else str(report))
                self.current_task = task_id
                self.status.set("任务已完成。" if current else "任务已暂停，可继续执行。")
                self.ask_button.state(["!disabled"])
                self.analyze_button.state(["!disabled"])
                continue
            if current:
                if event == "error":
                    label = "扫描失败" if work == "scan" else "提问失败"
                    hint = "请检查所选目录、模型和本地运行时，然后重试。"
                    self._status_detail(label, f"{hint}\n\n{result}")
                    if work == "ask":
                        self._clear_evidence(f"{label}。{hint}\n\n{result}")
                    else:
                        self.phase.set("学习中断 · 点击「查看状态」")
                elif work == "scan":
                    self._scan_complete(result)
                elif work == "ask":
                    self._display_answer(*result)
            elif work == "ask" and aborted == "ask":
                self._clear_evidence("已取消本次提问。")
                self.status.set("已取消本次提问。")
            self.ask_button.state(["!disabled"])
            self.analyze_button.state(["!disabled"])
        self._dispatch()
        self.root.after(POLL_ACTIVE_MS if self.active else POLL_IDLE_MS, self._poll)

    def _refresh_stats(self):
        try:
            stats = self.library.stats()
            self.index_size = stats.get("size") or 0
            self.stats.set(self._stats_text(stats))
        except Exception as exc:
            self.stats.set("索引暂不可读")
            self._status_detail("读取索引失败", str(exc))

    @staticmethod
    def _stats_text(stats):
        text = f"{stats['files']:,} 份文档   ·   {stats['chunks']:,} 个片段"
        size = stats.get("size") or 0
        if size >= 1 << 30:
            text += f"   ·   {size / (1 << 30):.1f} GB"
        return text

    def _scan_complete(self, result):
        self._learning_progress({**result, "phase": "complete"})
        if "files" in result and "chunks" in result:
            self.index_size = result.get("size") or self.index_size
            self.stats.set(self._stats_text(result))
        else:
            self._refresh_stats()
        stamp = time.strftime("%H:%M")
        errors = result.get("errors") or []
        counts = (f"已学习 {result.get('indexed', 0)} 份，"
                  f"无变化 {result.get('unchanged', 0)} 份，移除 {result.get('removed', 0)} 份。"
                  f"\n新计算 {result.get('encoded', 0)} 个向量，复用 {result.get('reused', 0)} 个片段。")
        if errors:
            items = errors.items() if isinstance(errors, dict) else errors
            detail = "\n".join(map(str, items)) if isinstance(errors, (list, dict, tuple)) else str(errors)
            self._status_detail(f"{stamp} 扫描结束，部分文档未能处理", counts + "\n\n" + detail)
        else:
            self.status.set(f"{stamp} 扫描完成。{self.stats.get()}")
            self.details = self.status.get() + "\n" + counts

    def _status_detail(self, summary, detail):
        self.status.set(summary + "，请查看状态。")
        self.details = self.status.get() + "\n\n" + detail

    def _show_details(self):
        window = tk.Toplevel(self.root)
        window.title("学习与问答状态")
        window.transient(self.root)
        window.geometry(f"{px(640)}x{px(350)}")
        box, widget = _text(window, rows=10)
        box.pack(fill="both", expand=True, padx=px(12), pady=px(12))
        status = self.status.get()
        detail = self.details
        _write(widget, detail if detail.startswith(status) else
               status + ("\n\n最近一次记录\n" + detail if detail else ""))
        ttk.Button(window, text="关闭", command=window.destroy).pack(pady=(0, px(10)))

    def _clear_evidence(self, message):
        self.hits = []
        self.sources.delete(0, "end")
        self.source_path.set("")
        self.location.set("")
        self.open_button.state(["disabled"])
        if hasattr(self, "answer_clock"):
            self.answer_clock.set("")
        if hasattr(self, "trail_widget"):
            _write(self.trail_widget, "")
        self._last_answer = ""

    def _display_answer(self, answer, hits, trail=""):
        self._clear_evidence(answer)
        if self.answer_started is not None:
            self.answer_clock.set(f"完成 · {time.monotonic() - self.answer_started:.1f} 秒")
        self.hits = hits
        for index, hit in enumerate(hits):
            self.sources.insert("end", f"[{index + 1}]  {Path(hit['path']).name}  ·  {hit['location']}")
        citations = []
        for match in re.finditer(r"\[(\d+)\]", answer):
            index = int(match[1]) - 1
            if 0 <= index < len(hits):
                citations.append(index)
        if hits:
            self._choose_source(citations[0] if citations else 0)
        _write(self.trail_widget, trail or "")
        self._append_chat("助手", answer)
        self._save_turn(answer, hits)
        self.status.set("回答完成。点击引用编号可查看对应原文。" if citations else "本次查询缺少可引用的证据。")

    def _save_turn(self, answer, hits):
        """Store the turn in the conversation and extract verified facts into memory."""
        if self.memory is None or self.conversation_id is None:
            return
        citations = [{"path": hit["path"], "location": hit["location"], "snippet": hit["text"][:200]}
                     for hit in hits]
        self.memory.add_message(self.conversation_id, "assistant", answer, citations)
        claims = getattr(self.models, "last_claims", [])
        try:
            stored = self.memory.remember(self.conversation_id, claims, hits, embed=self.models.embed)
        except Exception:
            stored = 0
        if stored:
            self._refresh_memory()
        self._refresh_sessions()

    def _choose_source(self, index):
        self.sources.selection_clear(0, "end")
        self.sources.selection_set(index)
        self.sources.see(index)
        self._show_source()

    def _show_source(self):
        selected = self.sources.curselection()
        if not selected:
            return
        hit = self.hits[selected[0]]
        self.source_path.set(str(hit["path"]))
        self.location.set(str(hit["location"]))
        _write(self.excerpt, hit["text"])
        self.open_button.state(["!disabled"])

    def _open_source(self):
        path = self.source_path.get()
        try:
            if not _in_scope(path, [Path(p).resolve() for p in self.roots], self.extensions):
                raise OSError("文件已移动、删除或已离开学习范围。请重新扫描。")
            os.startfile(path)
        except OSError as exc:
            messagebox.showerror("无法打开文件", str(exc), parent=self.root)

    # ---- long-term memory -------------------------------------------------

    def _refresh_memory(self):
        if self.memory is None:
            return
        try:
            facts = self.memory.facts()
        except Exception as exc:
            self.memory_count.set("记忆不可读")
            self._status_detail("读取记忆失败", str(exc))
            return
        self.memory_count.set(f"{len(facts)} 条")
        _write(self.memory_list, "")
        if not facts:
            _write(self.memory_list, "还没有长期记忆。回答中通过引文校验的结论会自动记在这里。")
            return
        for fact in facts:
            source = f"{Path(fact['path']).name} {fact['location']}".strip() if fact["path"] else ""
            quote = fact["quote"]
            text = f"· {fact['content']}"
            if source:
                text += f"\n    出处：{source}"
            if quote:
                text += f"\n    引文：{quote[:80]}"
            _append(self.memory_list, text)

    def _clear_memory(self):
        if self.memory is None:
            return
        if not messagebox.askyesno("清除长期记忆", "确定要删除全部长期记忆吗？此操作不可撤销。",
                                   parent=self.root):
            return
        self.memory.clear_facts()
        self._refresh_memory()
        self.status.set("长期记忆已清空。")

    # ---- long-running tasks -----------------------------------------------

    def _refresh_tasks(self):
        if self.memory is None:
            return
        try:
            tasks = self.memory.tasks()
        except Exception as exc:
            self.task_status.set("任务不可读")
            self._status_detail("读取任务失败", str(exc))
            return
        self.task_status.set(f"{len(tasks)} 个")
        self.task_list.delete(0, "end")
        self._task_rows = tasks
        for row in tasks:
            state = {"running": "进行中", "paused": "已暂停", "done": "已完成"}.get(row["status"], row["status"])
            self.task_list.insert("end", f"[{state}] {row['title']}  {row['done']}/{row['total']} 步")

    def _create_task(self):
        goal = self.task_goal.get().strip()
        if not goal:
            self.status.set("请填写任务目标。")
            return
        if self.memory is None:
            return
        task_id = self.memory.create_task(goal)
        self.current_task = task_id
        self._refresh_tasks()
        self.status.set("任务已创建，正在分解步骤…")
        self._run_task_async(task_id, resume=False)

    def _resume_task(self):
        if self.current_task is None:
            self.status.set("请先在列表中选择一个任务。")
            return
        self._run_task_async(self.current_task, resume=True)

    def _run_task_async(self, task_id, resume):
        if self.active:
            self.status.set("正在处理其他任务，请稍候。")
            return
        revision = self.revision
        cancel = self.cancel = threading.Event()
        self.active = "task"
        self.ask_button.state(["disabled"])
        self.analyze_button.state(["disabled"])

        def run():
            try:
                runner = TaskRunner(self.library, self.models, self.memory,
                                    progress=lambda message: self.events.put(("progress", revision, message)),
                                    cancelled=cancel.is_set)
                report = runner.execute(task_id, self.conversation_id, resume=resume)
                self.events.put(("task-done", revision, (task_id, report)))
            except Cancelled:
                self.events.put(("task-done", revision, (task_id, "任务已暂停，可以随时继续。")))
            except Exception as exc:
                self.events.put(("error", revision, f"任务失败：{exc}"))

        threading.Thread(target=run, name="LearnEvery-task", daemon=True).start()

    def _show_task(self):
        selected = self.task_list.curselection()
        if not selected or self.memory is None:
            return
        rows = getattr(self, "_task_rows", [])
        if selected[0] >= len(rows):
            return
        row = rows[selected[0]]
        self.current_task = row["id"]
        task = self.memory.task(row["id"])
        if not task:
            return
        lines = [f"目标：{task['goal']}", ""]
        for index, step in enumerate(task["steps"], 1):
            mark = {"done": "完成", "failed": "失败", "pending": "待执行"}.get(step.get("status"), step.get("status"))
            lines.append(f"{index}. [{mark}] {step['question']}")
            if step.get("answer"):
                lines.append(f"   {step['answer']}")
            for citation in step.get("citations", []):
                lines.append(f"   ↳ {Path(citation['path']).name} {citation['location']}")
        _write(self.task_report, "\n".join(lines))

    def _delete_task(self):
        if self.memory is None or self.current_task is None:
            return
        self.memory.delete_task(self.current_task)
        self.current_task = None
        self._refresh_tasks()
        _write(self.task_report, "")
        self.status.set("任务已删除。")

    def close(self):
        self.stopping.set()
        self.cancel.set()
        getattr(self.library, "close", lambda: None)()
        if self.memory is not None:
            self.memory.close()
        self.root.destroy()


def run(library, models, data_dir: Path, memory=None):
    root = tk.Tk()
    desktop = Desktop(root, library, models, data_dir, memory)
    try:
        root.mainloop()
    finally:
        desktop.stopping.set()
        desktop.cancel.set()
