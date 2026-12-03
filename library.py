"""Offline document extraction, incremental storage and hybrid retrieval."""
import codecs
import csv
import io
import os
import posixpath
import re
import sqlite3
import stat
import threading
import unicodedata
from collections import defaultdict
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from itertools import islice
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pypdf import PdfReader

import vector_index as ann


EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".md", ".txt", ".csv"})
CHUNK_SIZE = 480
OVERLAP = 64
TEXT_LIMIT = 8 * 1024 * 1024   # larger text files are streamed instead of read whole
CACHE_HEADROOM = 4096          # spare matrix rows so incremental syncs need no reallocation
HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f"
WORDS = re.compile(rf"[{HAN}]+|[^\W_{HAN}]+")


def _terms(text, index=False):
    for match in WORDS.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match.group()
        if not re.fullmatch(rf"[{HAN}]+", word):
            yield word
        else:
            if index or len(word) == 1:
                yield from word
            for i in range(len(word) - 1):
                yield word[i:i + 2]


def _split(text):
    """Split on a nearby sentence boundary when available, retaining context."""
    offset = 0
    while offset < len(text):
        end = min(offset + CHUNK_SIZE, len(text))
        if end < len(text):
            last_break = max(text.rfind(mark, end - 110, end) for mark in "。！？；\n. ")
            if last_break >= 0:
                end = last_break + 1
        chunk = text[offset:end].strip()
        if chunk:
            yield chunk
        if end == len(text):
            break
        offset = end - OVERLAP


def _bom(sample):
    """Encoding implied by a byte-order mark; None for plain text."""
    if sample.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF32_LE)):
        return "utf-32"
    if sample.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        return "utf-16"
    if sample.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if b"\x00" in sample:
        raise ValueError("文件含无法识别的二进制内容")
    return None


def _decoding(path):
    """Encoding of a large text file: utf-8, or gb18030 for legacy Chinese text."""
    with path.open("rb") as file:
        sample = file.read(65536)
    encoding = _bom(sample)
    if encoding:
        return encoding
    # Chinese legacy encodings can start with a lengthy ASCII header.
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with path.open("rb") as file:
            for block in iter(lambda: file.read(65536), b""):
                decoder.decode(block)
            decoder.decode(b"", final=True)
        return "utf-8"
    except UnicodeDecodeError:
        return "gb18030"


def _text_sections(path):
    table = path.suffix.lower() == ".csv"
    if path.stat().st_size > TEXT_LIMIT:
        with path.open(encoding=_decoding(path), newline="") as stream:
            yield from _stream_sections(stream, table)
        return
    # Typical files fit in memory: read and decode once instead of
    # validating the whole file and then reading it a second time.
    data = path.read_bytes()
    encoding = _bom(data[:65536])
    try:
        text = data.decode(encoding or "utf-8")
    except UnicodeDecodeError:
        text = data.decode("gb18030")
    yield from _stream_sections(io.StringIO(text, newline=""), table)


def _stream_sections(stream, table):
    if table:
        reader = csv.reader(stream)
        header = None
        while True:
            start = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if not any(value.strip() for value in row):
                continue
            location = _range("行", start, reader.line_num)
            if header:
                values = [f"{header[i]}：{value}" if i < len(header) and header[i] else value
                          for i, value in enumerate(row) if value.strip()]
            else:
                values = row
            yield location, " | ".join(values)
            if header is None:
                header = row
        return
    lines = []
    start = length = last = 0
    for number, line in enumerate(stream, 1):
        line = line.strip()
        if lines and (not line or length + len(line) > CHUNK_SIZE):
            yield _range("行", start, last), "\n".join(lines)
            lines = []
            length = 0
        if line:
            if not lines:
                start = number
            lines.append(line)
            length += len(line) + 1
            last = number
    if lines:
        yield _range("行", start, last), "\n".join(lines)


def _range(unit, start, end):
    return f"第 {start} {unit}" if start == end else f"第 {start}–{end} {unit}"


def _relationships(archive, document):
    parent, name = posixpath.split(document)
    rels = ET.fromstring(archive.read(f"{parent}/_rels/{name}.rels"))
    return {item.get("Id"): posixpath.normpath(posixpath.join(parent, item.attrib["Target"])).lstrip("/")
            for item in rels if item.get("TargetMode") != "External"}


def _rel_id(element):
    return next((value for attr, value in element.attrib.items() if attr.endswith("}id")), "")


def _paragraph_text(node):
    output = []
    for child in node.iter():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "t":
            output.append(child.text or "")
        elif tag in {"br", "cr"}:
            output.append("\n")
        elif tag == "tab":
            output.append("\t")
    return "".join(output).strip()


def _children(parent, tags):
    """Walk transparent OOXML wrappers, stopping at each matching block."""
    for child in parent:
        if child.tag.rsplit("}", 1)[-1] in tags:
            yield child
        else:
            yield from _children(child, tags)


def _looks_like_header(values):
    return (len(values) >= 2 and len(set(values)) == len(values)
            and all(len(value) <= 60 and any(c.isalpha() for c in value) for value in values))


def _word_sections(archive):
    document = ET.fromstring(archive.read("word/document.xml"))
    paragraphs = tables = 0

    def table_sections(table):
        nonlocal tables
        tables += 1
        table_number = tables
        header = []
        for number, row in enumerate(_children(table, {"tr"}), 1):
            values = []
            nested = []
            for cell in _children(row, {"tc"}):
                parts = []
                for block in _children(cell, {"p", "tbl"}):
                    if block.tag.endswith("}tbl"):
                        nested.append(block)
                    else:
                        parts.append(_paragraph_text(block))
                values.append(" ".join(filter(None, parts)))
            text = " | ".join(f"{header[i]}：{v}" if i < len(header) else v
                              for i, v in enumerate(values) if v)
            if text:
                yield f"表 {table_number} · 第 {number} 行", text
            if number == 1 and _looks_like_header(values):
                header = values
            for child in nested:
                yield from table_sections(child)

    for block in _children(document, {"p", "tbl"}):
        if block.tag.endswith("}tbl"):
            yield from table_sections(block)
        else:
            paragraphs += 1
            yield f"第 {paragraphs} 段", _paragraph_text(block)


def _excel_styles(archive):
    if "xl/styles.xml" not in archive.NameToInfo:
        return []
    styles = ET.fromstring(archive.read("xl/styles.xml"))
    builtins = {9: "0%", 10: "0.00%", 22: "ymd hms", 45: "ms", 46: "[h]:mm:ss", 47: "ms"}
    for fmt in (14, 15, 16, 17, 27, 28, 29, 30, 31, 34, 35, 36, 50, 51, 52, 53, 54, 57, 58):
        builtins[fmt] = "ymd"
    for fmt in (18, 19, 20, 21, 32, 33, 55, 56):
        builtins[fmt] = "hms"
    for fmt in styles.findall("{*}numFmts/{*}numFmt"):
        builtins[int(fmt.attrib["numFmtId"])] = fmt.attrib["formatCode"]
    return [builtins.get(int(xf.get("numFmtId", 0)), "")
            for xf in styles.findall("{*}cellXfs/{*}xf")]


def _excel_number(value, format_code, mac_epoch):
    # Strip literals, colors and locale tags so a quoted "%" or "days" stays literal.
    pattern = re.sub(r'"[^"]*"|\\.|_.|\*.', "", format_code).lower().split(";", 1)[0]
    duration = re.search(r"\[([hms])\1*\]", pattern)
    pattern = re.sub(r"\[[^\]]*\]", "", pattern)
    try:
        number = Decimal(value)
        if "%" in pattern:
            decimals = re.search(r"\.([0#]+)", pattern)
            places = decimals.group(1) if decimals else ""
            percent = number * (100 ** pattern.count("%"))
            percent = percent.quantize(Decimal(1).scaleb(-len(places)), rounding=ROUND_HALF_UP)
            result = format(percent, "f")
            for _ in range(places.count("#")):
                if not result.endswith("0"):
                    break
                result = result[:-1]
            return result.rstrip(".") + "%"
        has_time = re.search("[hs]", pattern)
        has_date = re.search("[yd]", pattern) or ("m" in pattern and not has_time)
        if not (has_time or has_date or duration):
            return value
        day, millis = divmod(round(number * 86400000), 86400000)
        if duration:
            seconds = round(number * 86400)
            hours, rem = divmod(abs(seconds), 3600)
            minutes, secs = divmod(rem, 60)
            return f"{'-' if seconds < 0 else ''}{hours}:{minutes:02}:{secs:02}"
        hours, rem = divmod(millis, 3600000)
        minutes, rem = divmod(rem, 60000)
        secs, ms = divmod(rem, 1000)
        clock = f"{hours:02}:{minutes:02}:{secs:02}"
        if ms:
            clock += f".{ms:03}"
        if not has_date:
            return clock
        if not mac_epoch and day == 60:
            calendar = "1900-02-29"  # Excel's historical fictitious leap day.
        else:
            epoch = date(1904, 1, 1) if mac_epoch else date(1899, 12, 31)
            calendar = (epoch + timedelta(days=day - int(not mac_epoch and day > 60))).isoformat()
        return f"{calendar} {clock}" if has_time else calendar
    except (InvalidOperation, ValueError, OverflowError):
        return value


def _xlsx_sections(archive):
    document = "xl/workbook.xml"
    book = ET.fromstring(archive.read(document))
    targets = _relationships(archive, document)
    props = book.find("{*}workbookPr")
    mac_epoch = props is not None and props.get("date1904", "").lower() in {"1", "true"}
    formats = _excel_styles(archive)
    strings = []
    if "xl/sharedStrings.xml" in archive.NameToInfo:   # namelist() rebuilds the whole listing
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = [_paragraph_text(si) for si in root.findall("{*}si")]
    for sheet in book.findall(".//{*}sheets/{*}sheet"):
        target = targets.get(_rel_id(sheet))
        if not target or "chartsheets/" in target:
            continue
        header = {}
        with archive.open(target) as stream:
            previous = 0
            for _, row in ET.iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                number = int(row.get("r", previous + 1))
                previous = number
                values = {}
                for index, cell in enumerate(row.findall("{*}c")):
                    col = re.sub(r"\d", "", cell.get("r", str(index))) or str(index)
                    kind = cell.get("t")
                    value = cell.findtext("{*}v", default="")
                    if kind == "s" and value:
                        value = strings[int(value)]
                    elif kind == "inlineStr":
                        value = _paragraph_text(cell)
                    elif kind == "b":
                        value = "TRUE" if value == "1" else "FALSE"
                    elif not value and cell.find("{*}f") is not None:
                        value = "=" + cell.findtext("{*}f", default="")
                    elif kind in {None, "n"} and value and formats:
                        style = int(cell.get("s", 0))
                        if 0 <= style < len(formats) and formats[style]:
                            value = _excel_number(value, formats[style], mac_epoch)
                    if value.strip():
                        values[col] = value
                row.clear()
                if values:
                    text = " | ".join(f"{header[col]}：{value}" if col in header else value
                                      for col, value in values.items())
                    yield f"工作表「{sheet.get('name')}」· 第 {number} 行", text
                    if number == 1 and _looks_like_header(list(values.values())):
                        header = values


def _sections(path):
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".csv"}:
        yield from _text_sections(path)
    elif ext == ".pdf":
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            for number, page in enumerate(reader.pages, 1):
                yield f"第 {number} 页", page.extract_text() or ""
    else:
        with ZipFile(path) as archive:
            if ext == ".docx":
                yield from _word_sections(archive)
            elif ext == ".xlsx":
                yield from _xlsx_sections(archive)
            elif ext == ".pptx":
                document = "ppt/presentation.xml"
                presentation = ET.fromstring(archive.read(document))
                targets = _relationships(archive, document)
                for number, slide in enumerate(presentation.findall(".//{*}sldIdLst/{*}sldId"), 1):
                    root = ET.fromstring(archive.read(targets[_rel_id(slide)]))
                    paras = (_paragraph_text(para) for para in root.findall(".//{*}p"))
                    yield f"第 {number} 张幻灯片", "\n".join(filter(None, paras))


def _key(path):
    return os.path.normcase(os.path.abspath(path))


def _within(key, directory):
    return key == directory or key.startswith(directory.rstrip(os.sep) + os.sep)


def _skip_entry(info):
    # Reparse points, offline files and recall-on-access/recall-on-open
    # placeholders can redirect a local read or trigger a cloud download.
    skip_attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT | 0x1000 | 0x40000 | 0x400000
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & skip_attributes)


def _network_root(path):
    if os.name != "nt":
        return False
    if str(path).startswith("\\\\"):
        return True
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4  # DRIVE_REMOTE


class _Cancelled(Exception):
    pass


def _check_cancel(cancelled):
    if cancelled():
        raise _Cancelled()


def _prepare_roots(roots, failed, errors):
    """Validate roots without touching network paths; return canonical folders.

    os.path.realpath expands 8.3 short names (C:\\Users\\ADMINI~1) to the long
    form, so every later path comparison uses the canonical spelling.
    """
    todo = []
    for root in roots:
        folder = Path(root)
        try:
            if _network_root(folder):
                errors.append(f"{folder}：已跳过网络路径")
            elif any(_skip_entry(parent.lstat()) for parent in (*reversed(folder.parents), folder)):
                errors.append(f"{folder}：已跳过链接或云端占位目录")
            else:
                todo.append(Path(os.path.realpath(folder)))
        except FileNotFoundError:
            continue
        except OSError as exc:
            failed.add(_key(folder))
            errors.append(f"{folder}：{exc}")
    return todo


def _walk(roots, extensions, failed, errors, cancelled, on_directory):
    """Yield (path, info) below prepared roots; never follows links or placeholders."""
    visited = set()
    todo = list(roots)
    while todo:
        _check_cancel(cancelled)
        folder = todo.pop()
        key = _key(folder)
        if key in visited:
            continue
        visited.add(key)
        on_directory(folder)
        try:
            if _skip_entry(folder.lstat()) or _key(os.path.realpath(folder)) != key:
                continue
            with os.scandir(folder) as entries:
                for entry in entries:
                    _check_cancel(cancelled)
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError as exc:
                        failed.add(_key(entry.path))
                        errors.append(f"{entry.path}：{exc}")
                        continue
                    if _skip_entry(info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        todo.append(Path(entry.path))
                    elif (stat.S_ISREG(info.st_mode) and not entry.name.startswith("~$")
                          and os.path.splitext(entry.name)[1].lower() in extensions):
                        yield Path(entry.path), info
        except FileNotFoundError:
            continue
        except OSError as exc:
            failed.add(key)
            errors.append(f"{folder}：{exc}")


SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, path TEXT NOT NULL,
    size INTEGER NOT NULL, modified INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    location TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_file ON chunks(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS keywords USING fts5(terms);
CREATE TRIGGER IF NOT EXISTS chunk_delete AFTER DELETE ON chunks
BEGIN
    DELETE FROM keywords WHERE rowid=old.id;
END;
CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, revision INTEGER NOT NULL);
INSERT OR IGNORE INTO state VALUES (1, 0);
CREATE TABLE IF NOT EXISTS ann_dead (chunk_id INTEGER PRIMARY KEY);
"""


class Library:
    def __init__(self, db_path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = None
        self._cache_lock = threading.RLock()
        self._sync_lock = threading.Lock()
        self._changes = []      # (revision before, revision after, removed ids, added ids)
        self._revision = 0
        self._ann = None        # approximate index over large corpora; None -> exact scan
        self._count, self._count_revision = 0, None
        self._building = threading.Event()
        self._stop_build = threading.Event()
        self._build_thread = None
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            self._revision = db.execute("SELECT revision FROM state").fetchone()[0]
            self._open_index(db)

    @property
    def index_folder(self):
        return self.path.with_name(self.path.name + ".ann")

    def _open_index(self, db):
        """Attach a persisted base index; everything else is derived from SQLite."""
        size = db.execute("SELECT length(vector)/4 FROM chunks LIMIT 1").fetchone()
        if size:
            base = ann.AnnIndex.open(self.index_folder, size[0])
            if base is not None:
                base.verify(db)   # cheap: only falls back to a full scan when the counts differ
                self._ann = base

    def index_status(self):
        """'ann' (base index in use), 'building', or 'exact' (exact scan)."""
        if self._building.is_set():
            return "building"
        return "ann" if self._ann is not None else "exact"

    def close(self):
        """Stop a background index build and release the index files; committed data stays valid."""
        self._stop_build.set()
        if self._ann is not None:
            with self._cache_lock:
                if self._ann is not None:
                    self._ann.close()
                    self._ann = None
        self._cache = None

    def build_index(self, on_progress=None, on_done=None):
        """Start a background build of the base index when the corpus is large enough.

        Returns True if a build was started. Queries keep working while it runs;
        on_done receives None or the error message when the build ends.
        """
        if ann.faiss is None or self._building.is_set():
            return False
        if self._ann is not None and not self._ann.needs_rebuild():
            return False
        with closing(self._connect()) as db:
            row = db.execute("SELECT count(*), max(length(vector))/4 FROM chunks").fetchone()
        if not row or row[0] < ann.MIN_ROWS or not row[1]:
            return False
        self._building.set()
        self._stop_build.clear()
        self._build_thread = threading.Thread(target=self._build, args=(row[1], on_progress, on_done),
                                               name="LearnEvery-index", daemon=True)
        self._build_thread.start()
        return True

    def _build(self, dimension, on_progress, on_done):
        error = None
        try:
            with closing(self._connect()) as db:
                fresh = ann.AnnIndex.build(self.index_folder, db, dimension, on_progress,
                                           cancelled=self._stop_build.is_set)
            if fresh is not None:
                with closing(self._connect()) as db, self._cache_lock:
                    fresh.reconcile(db)
                    self._ann, self._cache = fresh, None   # release the exact matrix
                    self._changes.clear()
                    self._revision = db.execute("SELECT revision FROM state").fetchone()[0]
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            self._building.clear()
            if on_done is not None:
                on_done(error)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def stats(self):
        with closing(self._connect()) as db:
            files, chunks = db.execute(
                "SELECT (SELECT count(*) FROM files), (SELECT count(*) FROM chunks)"
            ).fetchone()
            try:
                size = self.path.stat().st_size
            except OSError:
                size = 0
            return {"files": files, "chunks": chunks, "size": size}

    @staticmethod
    def _remove(db, keys):
        """Delete files by key; return the ids of the chunks they owned."""
        if not keys:
            return []
        with db:
            removed = []
            for start in range(0, len(keys), 500):
                part = keys[start:start + 500]
                removed += [chunk_id for chunk_id, in db.execute(
                    "SELECT c.id FROM chunks c JOIN files f ON c.file_id=f.id WHERE f.key IN ("
                    + ",".join("?" * len(part)) + ")", part)]
            db.executemany("DELETE FROM files WHERE key=?", ((key,) for key in keys))
            db.execute("UPDATE state SET revision=revision+1")
            if removed:
                # Remember the tombstones so an approximate index can exclude them
                # without rescanning the whole chunk table on the next start.
                db.executemany("INSERT OR IGNORE INTO ann_dead(chunk_id) VALUES (?)",
                               ((chunk_id,) for chunk_id in removed))
        return removed

    def _record(self, db, removed, added):
        """Remember a committed change so the vector cache is patched, not reloaded."""
        revision = db.execute("SELECT revision FROM state").fetchone()[0]
        if revision != self._revision:
            self._changes.append((self._revision, revision, removed, added))
            self._revision = revision
        if self._ann is not None and (removed or added):
            with self._cache_lock:
                self._ann.change(db, removed, added)

    def sync(self, roots, extensions, embed, progress, cancelled, *, on_progress=None):
        roots = list(dict.fromkeys(os.path.abspath(root) for root in roots if root))
        extensions = EXTENSIONS.intersection(ext.lower() for ext in extensions)
        report = dict(indexed=0, unchanged=0, failed=0, removed=0, encoded=0, reused=0,
                      total=None, found=0, files=0, chunks=0, errors=[], cancelled=False)
        failed = set()
        roots = list(dict.fromkeys(_prepare_roots(roots, failed, report["errors"])))
        root_keys = [_key(root) for root in roots]

        def emit(phase, path="", parts_done=0, parts_total=None):
            if on_progress is not None:
                snapshot = {k: v for k, v in report.items() if k != "errors"}
                snapshot.update(phase=phase, path=str(path), parts_done=parts_done, parts_total=parts_total,
                                done=report["indexed"] + report["unchanged"] + report["failed"])
                on_progress(snapshot)

        emit("discover")
        with self._sync_lock, closing(self._connect()) as db:
            old = {key: (size, modified) for key, size, modified in
                   db.execute("SELECT key,size,modified FROM files")}
            # Live document and chunk counts, maintained as changes commit so the
            # interface shows them while a long first import is still running.
            report["files"], report["chunks"] = db.execute(
                "SELECT (SELECT count(*) FROM files), (SELECT count(*) FROM chunks)").fetchone()
            dropped = [key for key in old if os.path.splitext(key)[1].lower() not in extensions
                       or not any(_within(key, root) for root in root_keys)]
            gone = self._remove(db, dropped)
            self._record(db, gone, [])
            for key in dropped:
                del old[key]
            report["removed"] = len(dropped)
            report["files"] -= len(dropped)
            report["chunks"] -= len(gone)
            emit("discover")
            db.execute("CREATE TEMP TABLE stage (location TEXT, text TEXT, terms TEXT, vector BLOB)")
            db.execute("CREATE TEMP TABLE prior (text TEXT PRIMARY KEY, chunk_id INTEGER) WITHOUT ROWID")
            seen = set()
            changed = []
            try:
                directory_event = lambda folder: emit("discover", folder)
                for path, info in _walk(roots, extensions, failed, report["errors"], cancelled, directory_event):
                    key = _key(path)
                    seen.add(key)
                    report["found"] += 1
                    if old.get(key) == (info.st_size, info.st_mtime_ns):
                        report["unchanged"] += 1
                    else:
                        changed.append((path, key, info))
                    if report["found"] % 32 == 0:
                        emit("discover", path.parent)
                report["total"] = report["found"]
                for path, key, info in changed:
                    _check_cancel(cancelled)
                    progress(f"正在学习 {path}")
                    try:
                        encoded, reused, replaced, chunks = self._index_file(db, path, key, info, embed, cancelled, emit)
                        report["indexed"] += 1
                        report["encoded"] += encoded
                        report["reused"] += reused
                        report["files"] += key not in old
                        report["chunks"] += chunks - replaced
                        emit("parse", path, chunks)
                    except _Cancelled:
                        raise
                    except Exception as exc:
                        report["failed"] += 1
                        message = f"{path}：{exc}"
                        if key in old:
                            message += "（保留上次成功索引的版本）"
                        report["errors"].append(message)
                        progress(message)
                        emit("parse", path)
                emit("reconcile")
                missing = [key for key in old.keys() - seen
                           if not any(_within(key, blocked) for blocked in failed)]
                gone = self._remove(db, missing)
                self._record(db, gone, [])
                report["removed"] += len(missing)
                report["files"] -= len(missing)
                report["chunks"] -= len(gone)
            except _Cancelled:
                report["cancelled"] = True
        emit("paused" if report["cancelled"] else "complete")
        return {**report, **self.stats()}

    def _index_file(self, db, path, key, info, embed, cancelled, emit):
        parts = ((location, chunk) for location, text in _sections(path)
                 for chunk in _split(text.strip()))
        with db, closing(parts):
            emit("parse", path)
            db.execute("DELETE FROM stage")
            db.execute("DELETE FROM prior")
            db.execute("INSERT OR IGNORE INTO prior SELECT text,c.id FROM chunks c JOIN files f "
                       "ON f.id=c.file_id WHERE f.key=?", (key,))
            size = db.execute("SELECT length(vector)/4 FROM chunks LIMIT 1").fetchone()
            dimension = size[0] if size else None
            count = 0
            while True:
                _check_cancel(cancelled)
                batch = list(islice(parts, 128))
                if not batch:
                    break
                db.executemany("INSERT INTO stage(location,text) VALUES (?,?)", batch)
                count += len(batch)
                emit("parse", path, count)
            if not count:
                raise ValueError("无可提取文字（空文档或扫描图片）")
            encoded = done = 0
            while done < count:
                _check_cancel(cancelled)
                emit("encode", path, done, count)
                batch = db.execute("SELECT s.rowid,s.text,c.vector FROM stage s "
                                   "LEFT JOIN prior p ON p.text=s.text LEFT JOIN chunks c ON c.id=p.chunk_id "
                                   "WHERE s.rowid>? ORDER BY s.rowid LIMIT 12", (done,)).fetchall()
                texts = list(dict.fromkeys(text for _, text, blob in batch if blob is None))
                fresh = {}
                if texts:
                    vectors = np.asarray(embed(texts), dtype="<f4")
                    if (vectors.ndim != 2 or len(vectors) != len(texts) or not vectors.shape[1]
                        or (dimension is not None and dimension != vectors.shape[1])
                        or not np.isfinite(vectors).all()):
                        raise ValueError("向量服务返回了无效的数据或维数不一致")
                    dimension = vectors.shape[1]
                    norms = np.linalg.norm(vectors, axis=1)
                    if (norms <= 0).any() or not np.isfinite(norms).all():
                        raise ValueError("向量服务返回了无效的向量长度")
                    fresh = {text: vec.tobytes() for text, vec in zip(texts, vectors / norms[:, None])}
                    encoded += len(texts)
                rows = [(" ".join(_terms(text + " " + path.stem, index=True)),
                         blob if blob is not None else fresh[text], rowid) for rowid, text, blob in batch]
                db.executemany("UPDATE stage SET terms=?,vector=? WHERE rowid=?", rows)
                done += len(batch)
            _check_cancel(cancelled)
            emit("write", path, count, count)
            final = path.lstat()
            if (_skip_entry(final) or _key(os.path.realpath(path)) != key
                    or (final.st_mtime_ns, final.st_size) != (info.st_mtime_ns, info.st_size)):
                raise ValueError("读取期间文件已变化，请重新学习")
            removed = [chunk_id for chunk_id, in db.execute(
                "SELECT c.id FROM chunks c JOIN files f ON c.file_id=f.id WHERE f.key=?", (key,))]
            db.execute("DELETE FROM files WHERE key=?", (key,))
            if removed:
                db.executemany("INSERT OR IGNORE INTO ann_dead(chunk_id) VALUES (?)",
                               ((chunk_id,) for chunk_id in removed))
            file_id = db.execute("INSERT INTO files(key,path,size,modified) VALUES (?,?,?,?)",
                                 (key, str(path), info.st_size, info.st_mtime_ns)).lastrowid
            # Allocate identical integer IDs for the content and FTS tables.
            base = db.execute("SELECT coalesce(max(id),0) FROM chunks").fetchone()[0]
            db.execute("INSERT INTO chunks SELECT ?+rowid,?,location,text,vector FROM stage",
                       (base, file_id))
            db.execute("INSERT INTO keywords(rowid,terms) SELECT ?+rowid,terms FROM stage", (base,))
            db.execute("UPDATE state SET revision=revision+1")
        self._record(db, removed, list(range(base + 1, base + count + 1)))
        return encoded, count - encoded, len(removed), count

    def _vectors(self, db):
        """Chunk ids and their unit vectors as a shared float32 matrix.

        Hold the lock while reading the result: the matrix is patched in place.
        """
        revision = db.execute("SELECT revision FROM state").fetchone()[0]
        with self._cache_lock:
            cache = self._cache
            if cache is not None and cache[0] != revision and not self._patch(db, cache, revision):
                self._cache = cache = None  # Free the old matrix before allocating a new one.
            if cache is None:
                self._cache = cache = self._load(db, revision)
            return cache[1], cache[2][:len(cache[1])]

    def _load(self, db, revision):
        count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        size = db.execute("SELECT length(vector) FROM chunks LIMIT 1").fetchone()
        rows = count + max(CACHE_HEADROOM, count // 32)  # spare rows for later appends
        ids = np.empty(count, dtype=np.int64)
        matrix = np.empty((rows, (size[0] if size else 0) // 4), dtype="<f4")
        cursor = db.execute("SELECT id,vector FROM chunks ORDER BY id")
        start = 0
        while True:
            page = cursor.fetchmany(16384)
            if not page:
                break
            ids[start:start + len(page)] = np.fromiter((row[0] for row in page), dtype=np.int64, count=len(page))
            matrix[start:start + len(page)] = np.frombuffer(
                b"".join(row[1] for row in page), dtype="<f4").reshape(len(page), -1)
            start += len(page)
        self._changes.clear()
        self._revision = revision
        return [revision, ids[:start], matrix]

    def _patch(self, db, cache, revision):
        """Apply committed changes in place; False means the cache must be reloaded."""
        ids, matrix = cache[1], cache[2]
        current = cache[0]
        for before, after, removed, added in self._changes:
            if before != current:
                break
            if removed:
                dead = np.isin(ids, np.asarray(removed, dtype=np.int64))
                if dead.any():
                    self._compact(ids, matrix, dead)
                    ids = ids[~dead]
            if added:
                fresh = self._fetch(db, added)
                if fresh is None or fresh.shape[1] != matrix.shape[1] or len(ids) + len(added) > len(matrix):
                    break
                matrix[len(ids):len(ids) + len(added)] = fresh
                ids = np.concatenate((ids, np.asarray(added, dtype=np.int64)))
            current = after
        if current != revision:
            self._cache = None
            return False
        cache[0], cache[1] = revision, ids
        return True

    @staticmethod
    def _fetch(db, added):
        vectors = {}
        for start in range(0, len(added), 500):
            part = added[start:start + 500]
            vectors.update(db.execute("SELECT id,vector FROM chunks WHERE id IN ("
                                      + ",".join("?" * len(part)) + ")", part))
        try:
            raw = b"".join(vectors[chunk_id] for chunk_id in added)
        except KeyError:
            return None
        return np.frombuffer(raw, dtype="<f4").reshape(len(added), -1)

    @staticmethod
    def _compact(ids, matrix, dead):
        """Drop dead rows by moving surviving blocks down in bounded slices.

        Each block after a hole is still at its original position when it is
        moved; only the destination shifts by the total width of earlier holes.
        """
        positions = np.flatnonzero(dead)
        boundaries = np.flatnonzero(np.diff(positions) > 1)
        starts = np.r_[0, boundaries + 1]
        ends = np.r_[boundaries, len(positions) - 1]
        shifted = 0
        for index, end in enumerate(ends):
            hole_end = positions[end] + 1
            block_end = positions[starts[index + 1]] if index + 1 < len(starts) else len(ids)
            shifted += hole_end - positions[starts[index]]
            for low in range(hole_end, block_end, 8192):
                high = min(low + 8192, block_end)
                matrix[low - shifted:high - shifted] = matrix[low:high]

    def _dense(self, db, query, k):
        """Up to k (chunk id, cosine) pairs, best first, from the index in use."""
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("查询向量与索引不兼容")
        query = query / norm
        if self._ann is not None:
            if query.shape != (self._ann.dimension,):
                raise ValueError("查询向量与索引不兼容")
            return self._ann.search(query, k)
        ids, matrix = self._vectors(db)
        if not len(ids):
            return []
        if query.shape != (matrix.shape[1],):
            raise ValueError("查询向量与索引不兼容")
        similarity = np.einsum("ij,j->i", matrix, query)
        count = min(len(ids), k)
        best = np.argpartition(-similarity, count - 1)[:count]
        best = best[np.lexsort((ids[best], -similarity[best]))]
        return [(int(ids[idx]), float(similarity[idx])) for idx in best if similarity[idx] > 0]

    def _distinctive(self, db, terms, revision):
        """Drop very common terms: bm25() must score every row an OR query matches,
        and a handful of frequent bigrams dominate that cost while adding noise."""
        if len(terms) <= 4:
            return terms
        if self._count_revision != revision:
            self._count, self._count_revision = db.execute("SELECT count(*) FROM chunks").fetchone()[0], revision
        if self._count < 10_000:
            return terms
        frequency = {term: db.execute("SELECT count(*) FROM keywords WHERE keywords MATCH ?",
                                      (f'"{term}"',)).fetchone()[0] for term in terms}
        rare = [term for term in terms if frequency[term] <= 0.02 * self._count]
        if len(rare) < 4:
            rare = sorted(terms, key=frequency.get)[:4]
        return rare

    def search(self, question, vector, limit=6):
        if limit <= 0 or not question.strip():
            return []
        candidates = max(32, limit * 5)
        ranks = defaultdict(float)
        cosine = {}
        lexical = set()
        with closing(self._connect()) as db:
            db.execute("BEGIN")  # Both retrieval paths must see the same revision.
            terms = list(dict.fromkeys(_terms(question)))[:96]
            if terms:
                terms = self._distinctive(db, terms, db.execute("SELECT revision FROM state").fetchone()[0])
            if terms:
                query = " OR ".join(f'"{term}"' for term in terms)
                sparse = db.execute("SELECT rowid FROM keywords WHERE keywords MATCH ? "
                                    "ORDER BY bm25(keywords),rowid LIMIT ?", (query, candidates))
                for rank, (chunk_id,) in enumerate(sparse):
                    lexical.add(chunk_id)
                    ranks[chunk_id] += 0.50 * 10 / (10 + rank)
            q = np.asarray(vector, dtype=np.float32)
            if q.size:
                with self._cache_lock:
                    dense = self._dense(db, q, candidates)
                for rank, (chunk_id, score) in enumerate(dense):
                    if score <= 0:
                        break
                    ranks[chunk_id] += 0.50 * 10 / (10 + rank)
                    cosine[chunk_id] = score
            hits = []
            for chunk_id in sorted(ranks, key=lambda i: (-ranks[i], i))[:limit]:
                path, loc, text = db.execute(
                    "SELECT f.path,c.location,c.text FROM chunks c JOIN files f ON c.file_id=f.id "
                    "WHERE c.id=?", (chunk_id,)).fetchone()
                hits.append(dict(path=path, location=loc, text=text, score=ranks[chunk_id],
                                 cosine=cosine.get(chunk_id, 0.0), keyword=chunk_id in lexical))
            best_cosine = max((hit["cosine"] for hit in hits), default=0.0)
            for hit in hits:
                hit["best_cosine"] = best_cosine
            return hits
