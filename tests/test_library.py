import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from library import Library


def vectors(texts):
    return [[1, 0] if "轮渡" in text else [0, 1] for text in texts]


def make_zip(path, entries):
    with ZipFile(path, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content.encode("utf-8"))


def make_pdf(path):
    writer = PdfWriter()
    writer.add_blank_page(width=450, height=400)
    page = writer.add_blank_page(width=450, height=400)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 40 320 Td (ferry costs 18 yuan) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.docs = self.base / "手册"
        self.docs.mkdir()
        self.db = self.base / "data" / "library.sqlite3"
        self.lib = Library(self.db)

    def sync(self, roots=None, extensions=None, embed=vectors, cancelled=lambda: False):
        return self.lib.sync(
            [str(path) for path in ([self.docs] if roots is None else roots)],
            [".md", ".txt"] if extensions is None else extensions,
            embed, lambda event: None, cancelled)

    def test_incremental_changes_deselection_and_deletion(self):
        sub = self.docs / "二级"
        sub.mkdir()
        md = self.docs / "项目.md"
        md.write_text("轮渡票价十九元", encoding="utf-8")
        txt = sub / "指南.TXT"
        txt.write_bytes("春日茶会十二点开始".encode("gb18030"))
        (sub / "ignored.csv").write_text("不应读取", encoding="utf8")
        self.assertEqual(self.sync(roots=[self.docs, sub])["indexed"], 2)
        self.lib = Library(self.db)
        self.assertEqual(self.sync()["unchanged"], 2)
        # Paths are canonical (realpath): 8.3 short names in the root are expanded.
        self.assertEqual(self.lib.search("春日茶会", [], 1)[0]["path"], str(txt.resolve()))
        self.assertEqual(self.lib.search("港口交通", [1, 0], 1)[0]["text"], "轮渡票价十九元")
        md.write_text("博物馆门票十元整", encoding="utf-8")
        self.assertEqual(self.sync()["indexed"], 1)
        self.assertEqual(self.lib.search("轮渡", [], 4), [])
        self.assertEqual(self.sync(extensions=[".md"])["removed"], 1)
        self.assertEqual(self.lib.search("茶会", [], 4), [])
        md.unlink()
        self.assertEqual(self.sync(extensions=[".md"])["removed"], 1)
        stats = self.lib.stats()
        self.assertEqual((stats["files"], stats["chunks"]), (0, 0))
        self.assertGreater(stats["size"], 0)
        self.sync()
        self.assertEqual(self.sync(roots=[])["files"], 0)

    def test_vector_dimension_mismatch_leaves_previous_index_searchable(self):
        doc = self.docs / "a.md"
        doc.write_text("普通轮渡", encoding="utf-8")
        self.sync()
        doc.write_text("新轮渡时间表", encoding="utf-8")
        report = self.sync(embed=lambda texts: [[1, 0, 0] for text in texts])
        self.assertTrue(report["errors"])
        self.assertEqual(self.lib.search("班次", [1, 0], 1)[0]["text"], "普通轮渡")

    def test_progress_counts_failures_and_reuses_only_unmodified_passages(self):
        events = []
        rows = self.docs / "清单.csv"
        rows.write_text("项目,金额\n茶,10\n水,15\n布,30", encoding="utf8")
        self.sync(extensions=[".csv"])
        rows.write_text("项目,金额\n茶,10\n水,25\n布,30", encoding="utf8")
        (self.docs / "异常.txt").write_bytes(b"\0\0")
        seen = []
        def record(texts):
            seen.extend(texts)
            return vectors(texts)
        report = self.lib.sync([str(self.docs)], [".csv", ".txt"], record, lambda _: None,
                               lambda: False, on_progress=events.append)
        self.assertEqual(len(seen), 1)
        self.assertIn("25", seen[0])
        self.assertEqual((report["total"], report["indexed"], report["failed"], report["reused"]), (2, 1, 1, 3))
        self.assertIsNone(events[0]["total"])
        self.assertEqual(events[-1]["done"], 2)
        self.assertEqual(events[-1]["phase"], "complete")
        self.assertTrue(any(e["path"] == str(rows.resolve()) and e["parts_total"] == 4 for e in events))
        self.assertIn("25", self.lib.search("25", [], 1)[0]["text"])

    def test_detects_network_roots_without_opening_them(self):
        import os
        if os.name != "nt":
            self.skipTest("Windows network path")
        from unittest.mock import patch
        with patch.object(Path, "lstat", side_effect=AssertionError("attempted network access")):
            result = self.sync(roots=[r"\\offline-intentionally-unavailable\files"])
        self.assertTrue(result["errors"])

    def test_failed_or_cancelled_update_preserves_whole_previous_file(self):
        doc = self.docs / "a.md"
        doc.write_text("交通补贴十二元", encoding="utf-8")
        self.sync()
        doc.write_text("员工餐补二十一元" * 800, encoding="utf-8")
        def bad_embeddings(texts):
            raise RuntimeError("模拟向量服务中断")
        self.assertTrue(self.sync(embed=bad_embeddings)["errors"])
        self.assertEqual(self.lib.stats()["chunks"], 1)
        self.assertEqual(self.lib.search("交通补贴", [], 1)[0]["text"], "交通补贴十二元")
        stopped = []
        def stop_after_embedding(texts):
            stopped.append(True)
            return vectors(texts)
        self.assertTrue(self.sync(embed=stop_after_embedding, cancelled=lambda: bool(stopped))["cancelled"])
        self.assertEqual(self.lib.search("员工餐补", [], 1), [])
        self.assertGreater(self.sync()["chunks"], 1)
        self.assertEqual(self.lib.search("交通补贴", [], 1), [])

    def test_short_name_root_is_canonicalised_and_indexed(self):
        """A root spelled with its real 8.3 alias used to be skipped silently (0 files, 0 errors)."""
        import ctypes
        import os
        if os.name != "nt":
            self.skipTest("Windows 8.3 aliases")
        (self.docs / "说明.txt").write_text("港珠澳大桥全长五十五公里", encoding="utf-8")
        buffer = ctypes.create_unicode_buffer(1024)
        if (not ctypes.windll.kernel32.GetShortPathNameW(str(self.docs), buffer, 1024)
                or buffer.value == str(self.docs)):
            self.skipTest("8.3 short names are not enabled on this volume")
        report = self.sync(roots=[buffer.value], extensions=[".txt"])
        self.assertEqual((report["indexed"], report["errors"]), (1, []))
        hit = self.lib.search("大桥", [], 1)[0]
        self.assertEqual(hit["path"], str((self.docs / "说明.txt").resolve()))
        self.assertNotIn("~", hit["path"])

    def test_progress_carries_live_document_and_chunk_counts(self):
        events = []
        first = self.docs / "a.md"
        first.write_text("轮渡票价十九元\n\n码头在东侧", encoding="utf-8")   # 2 chunks
        second = self.docs / "b.md"
        second.write_text("茶会在春日", encoding="utf-8")                   # 1 chunk
        def run():
            events.clear()
            return self.lib.sync([str(self.docs)], [".md"], vectors, lambda _: None, lambda: False,
                                 on_progress=events.append)
        report = run()
        per_file = [(e["files"], e["chunks"]) for e in events if e["phase"] == "parse" and e["path"] == str(first.resolve())]
        self.assertIn((1, 2), per_file)                 # header counts move as each file commits
        self.assertEqual((events[-1]["files"], events[-1]["chunks"]), (2, 3))
        self.assertEqual((report["files"], report["chunks"]), (2, 3))
        second.write_text("茶会在春日\n\n秋日在西湖", encoding="utf-8")     # re-indexed: files unchanged, chunks grow
        self.assertEqual((run()["files"], run()["chunks"]), (2, 4))
        first.unlink()
        events.clear()
        report = self.lib.sync([str(self.docs)], [".md"], vectors, lambda _: None, lambda: False, on_progress=events.append)
        self.assertEqual((report["removed"], report["files"], report["chunks"]), (1, 1, 2))

    @unittest.skipUnless(__import__("vector_index").faiss is not None, "faiss is not installed")
    def test_approximate_index_matches_exact_search_and_tracks_changes(self):
        import numpy as np
        import sqlite3
        import vector_index
        from contextlib import closing
        from unittest.mock import patch
        vectors = {}

        def distinct(texts):  # one fixed random vector per text, two dimensions per text
            for text in texts:
                vectors[text] = np.random.default_rng(len(text) * 7919 + sum(map(ord, text)) % 101).normal(size=8)
            return [list(vectors[text]) for text in texts]

        def results(queries, limit=3):
            return {q: [hit["text"] for hit in self.lib.search(q, list(vectors[q]), limit)] for q in queries}

        with patch.object(vector_index, "MIN_ROWS", 20):
            for i in range(25):
                (self.docs / f"文档{i}.md").write_text(f"第{i}份记录", encoding="utf-8")
            self.sync(embed=distinct)
            queries = [f"第{i}份记录" for i in range(0, 25, 5)]
            expected = results(queries)
            self.assertTrue(all(hits and hits[0] == q for q, hits in expected.items()))
            self.assertEqual(self.lib.index_status(), "exact")
            self.addCleanup(self.lib.close)
            done = []
            self.assertTrue(self.lib.build_index(on_done=done.append))
            self.lib._build_thread.join(60)
            self.assertEqual(done, [None])
            self.assertEqual(self.lib.index_status(), "ann")
            self.assertEqual(results(queries), expected)       # approximate == exact on this corpus
            self.assertIsNone(self.lib._cache)                   # the exact matrix was released
            # Dense-only probe: a query with no lexical overlap must rank by cosine, top hit first.
            # (8-bit quantization: the cosine of an identical vector is ≈ 0.999, not exactly 1.)
            for text in ("第3份记录", "第17份记录"):
                hits = self.lib.search("qqqq", list(vectors[text]), 3)
                self.assertEqual(hits[0]["text"], text)
                self.assertGreater(hits[0]["cosine"], 0.99)
                self.assertEqual([round(h["cosine"], 5) for h in hits], sorted((round(h["cosine"], 5) for h in hits), reverse=True))
            # Modify one document, delete one, add one: tombstones + overlay, no rebuild.
            (self.docs / "文档5.md").write_text("第5份记录已修订", encoding="utf-8")
            (self.docs / "文档10.md").unlink()
            (self.docs / "新增.md").write_text("新增的记录", encoding="utf-8")
            self.sync(embed=distinct)
            with closing(sqlite3.connect(self.db)) as raw:
                overlay = [row[0] for row in raw.execute(
                    "SELECT id FROM chunks WHERE text IN (?,?)", ("第5份记录已修订", "新增的记录"))]
            self.assertEqual(sorted(self.lib._ann.overlay_ids.tolist()), sorted(overlay))
            self.assertEqual(len(self.lib._ann.dead), 2)
            self.assertNotIn("第10份记录", [hit["text"] for hit in self.lib.search("第10份记录", list(vectors["第10份记录"]), 5)])
            self.assertEqual(results(["第5份记录已修订", "新增的记录"])["新增的记录"][0], "新增的记录")
            self.assertTrue(self.lib._ann.needs_rebuild())     # 3 stale rows of 25 exceeds 5 %
            # Reopen: tombstones and overlay are derived from SQLite, not from any log.
            self.lib.close()
            self.lib = Library(self.db)
            self.addCleanup(self.lib.close)
            self.assertEqual(self.lib.index_status(), "ann")
            self.assertEqual(len(self.lib._ann.dead), 2)
            self.assertEqual(len(self.lib._ann.overlay_ids), 2)
            self.assertNotIn("第10份记录", [hit["text"] for hit in self.lib.search("第10份记录", list(vectors["第10份记录"]), 5)])
            # A rebuild absorbs the changes and installs a new generation while the old one is mapped.
            done.clear()
            self.assertTrue(self.lib.build_index(on_done=done.append))
            self.lib._build_thread.join(60)
            self.assertEqual(done, [None])
            self.assertEqual((len(self.lib._ann.dead), len(self.lib._ann.overlay_ids)), (0, 0))
            self.assertEqual(self.lib._ann.generation, 1)
            self.assertTrue(self.lib._ann.base_path.exists())
            self.assertEqual(len(list(self.lib.index_folder.glob("base-*.faiss"))), 1)
            self.assertEqual(results(queries + ["第5份记录已修订", "新增的记录"])["新增的记录"][0], "新增的记录")

    def test_short_text_files_are_read_once_and_large_ones_stream(self):
        from unittest.mock import patch
        import library
        rows = self.docs / "表.csv"
        rows.write_text("项目,金额\n茶,10\n水,15\n", encoding="utf8")
        note = self.docs / "note.txt"
        note.write_text("第一行\n\n第二行\n", encoding="utf8")
        quick = {p.name: list(library._text_sections(p)) for p in (rows, note)}
        with patch.object(library, "TEXT_LIMIT", 4):
            streamed = {p.name: list(library._text_sections(p)) for p in (rows, note)}
        self.assertEqual(quick, streamed)
        self.assertEqual(quick["表.csv"][1], ("第 2 行", "项目：茶 | 金额：10"))

    def test_vector_cache_is_patched_after_sync_without_reloading(self):
        import sqlite3
        from contextlib import closing
        import numpy as np

        def distinct(texts):  # every text gets its own vector so misaligned rows are visible
            return [[float(len(text) % 50 + 1), float(sum(map(ord, text)) % 97 + 1)] for text in texts]

        def ids_match():
            with closing(sqlite3.connect(self.db)) as raw:
                rows = raw.execute("SELECT id,vector FROM chunks ORDER BY id").fetchall()
            cache = self.lib._cache
            if cache is None or [row[0] for row in rows] != cache[1].tolist():
                return False
            expected = np.array([np.frombuffer(row[1], dtype="<f4") for row in rows]).reshape(len(rows), -1)
            return np.array_equal(expected, cache[2][:len(rows)])

        doc = self.docs / "a.md"
        tail = "\n\n" + "\n\n".join(f"航线{i}" for i in range(30))
        doc.write_text("轮渡票价十九元\n\n" * 3 + "码头位置在东侧" + tail, encoding="utf-8")  # repeated sections
        (self.docs / "b.md").write_text("茶会在春日举行", encoding="utf-8")
        self.sync(embed=distinct)
        self.lib.search("轮渡", [1, 0], 5)
        cache = self.lib._cache
        self.assertTrue(ids_match())
        doc.write_text("轮渡票价二十五元\n\n" * 3 + "码头位置在西侧" + tail, encoding="utf-8")
        self.assertEqual(self.sync(embed=distinct)["indexed"], 1)
        self.lib.search("轮渡", [1, 0], 5)
        self.assertIs(self.lib._cache, cache)        # patched in place, not rebuilt
        self.assertTrue(ids_match())
        self.assertNotIn("十九", " ".join(h["text"] for h in self.lib.search("轮渡", [], 5)))
        (self.docs / "b.md").unlink()
        self.assertEqual(self.sync(embed=distinct)["removed"], 1)
        self.lib.search("茶会", [0, 1], 5)
        self.assertTrue(ids_match())
        self.assertEqual(self.lib.search("茶会", [], 5), [])

    def test_compact_moves_surviving_blocks_exactly(self):
        import numpy as np
        rng = np.random.default_rng(7)
        rows, columns = 40000, 3
        matrix = rng.random((rows, columns)).astype(np.float32)
        original = matrix.copy()
        ids = np.arange(rows)
        dead = np.zeros(rows, dtype=bool)
        dead[5:8] = dead[10] = dead[900:905] = dead[12000:12500] = dead[39999] = True  # holes spanning slices
        Library._compact(ids, matrix, dead)
        np.testing.assert_array_equal(matrix[: (~dead).sum()], original[~dead])

    def test_vector_cache_reloads_when_spare_rows_run_out(self):
        from unittest.mock import patch
        import library
        for i in range(6):
            (self.docs / f"{i}.md").write_text(f"记录编号{i}轮渡", encoding="utf-8")
        self.sync()
        with patch.object(library, "CACHE_HEADROOM", 1):
            self.lib.search("轮渡", [1, 0], 5)         # cache built with a single spare row
            cache = self.lib._cache
            self.assertEqual(len(cache[1]), 6)
            (self.docs / "新.md").write_text("新增轮渡记录\n\n第二条新增轮渡记录", encoding="utf-8")
            self.sync()                                 # two new chunks exceed the spare row
        self.lib.search("轮渡", [1, 0], 5)
        self.assertIsNot(self.lib._cache, cache)      # fell back to a full reload
        self.assertEqual(len(self.lib._cache[1]), 8)
        self.assertIn("第二条", self.lib.search("第二条", [1, 0], 1)[0]["text"])

    def test_office_pdf_and_csv_return_source_locations(self):
        rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
        relfile = 'http://schemas.openxmlformats.org/package/2006/relationships'
        word = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
        sheet = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
        slide = 'http://schemas.openxmlformats.org/presentationml/2006/main'
        draw = 'http://schemas.openxmlformats.org/drawingml/2006/main'
        make_zip(self.docs / "入职.docx", {
            "word/document.xml": f'<w:document xmlns:w="{word}"><w:body><w:p/><w:p><w:r><w:t>假期四天</w:t></w:r></w:p></w:body></w:document>'})
        make_zip(self.docs / "费用.xlsx", {
            "xl/workbook.xml": f'<workbook xmlns="{sheet}" xmlns:r="{rel}"><sheets><sheet name="餐费" sheetId="2" r:id="rA"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{relfile}"><Relationship Id="rA" Target="/xl/worksheets/sheet2.xml"/></Relationships>',
            "xl/sharedStrings.xml": f'<sst xmlns="{sheet}"><si><r><t>礼品</t></r><r><t>预算</t></r></si></sst>',
            "xl/worksheets/sheet2.xml": f'<worksheet xmlns="{sheet}"><sheetData><row r="17"><c r="B17" t="s"><v>0</v></c><c r="D17"><v>230</v></c></row></sheetData></worksheet>'})
        make_zip(self.docs / "年会.pptx", {
            "ppt/presentation.xml": f'<p:presentation xmlns:p="{slide}" xmlns:r="{rel}"><p:sldIdLst><p:sldId id="278" r:id="rB"/><p:sldId id="257" r:id="rA"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": f'<Relationships xmlns="{relfile}"><Relationship Id="rB" Target="slides/slide9.xml"/><Relationship Id="rA" Target="slides/slide2.xml"/></Relationships>',
            "ppt/slides/slide9.xml": f'<p:sld xmlns:p="{slide}"/>',
            "ppt/slides/slide2.xml": f'<p:sld xmlns:p="{slide}" xmlns:a="{draw}"><a:p><a:r><a:t>松鼠计划</a:t></a:r></a:p></p:sld>'})
        (self.docs / "清单.csv").write_text('用途,金额\n"风筝,活动",17\n', encoding="utf-8-sig")
        make_pdf(self.docs / "travel.pdf")
        result = self.sync(extensions=[".pdf", ".xlsx", ".docx", ".pptx", ".csv"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["files"], 5)
        for query, filename, location, value in [
            ("假期", "入职.docx", "2", "假期四天"), ("礼品预算", "费用.xlsx", "餐费", "230"),
            ("松鼠", "年会.pptx", "2", "松鼠计划"), ("风筝", "清单.csv", "2", "17"),
            ("ferry", "travel.pdf", "2", "18 yuan")]:
            with self.subTest(query=query):
                hit = self.lib.search(query, [], 1)[0]
                self.assertEqual(Path(hit["path"]).name, filename)
                self.assertIn(location, hit["location"])
                self.assertIn(value, hit["text"])
        self.assertIn("17", self.lib.search("礼品预算", [], 1)[0]["location"])

    def test_long_chinese_text_is_chunked_and_malformed_documents_reported(self):
        (self.docs / "课程.md").write_text("# 课程\n" + "甲" * 2000 + "下课铃响", encoding="utf8")
        (self.docs / "坏.pdf").write_bytes(b"oops")
        report = self.sync(extensions=[".md", ".pdf"])
        self.assertEqual(report["indexed"], 1)
        self.assertGreater(report["chunks"], 2)
        self.assertTrue(any("坏.pdf" in err for err in report["errors"]))
        hit = self.lib.search('下课铃响" OR *', [], 1)[0]
        self.assertIn("铃响", hit["text"])
        self.assertLessEqual(len(hit["text"]), 640)

    def test_word_table_row_retains_related_cells_and_source_position(self):
        w = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
        def row(values):
            return "<w:tr>" + "".join(
                f"<w:tc><w:p><w:r><w:t>{value}</w:t></w:r></w:p></w:tc>"
                for value in values) + "</w:tr>"
        table = row(["岗位", "每月津贴"]) + row(["潜水员", "800 元"]) + row(["航海员", "600 元"])
        make_zip(self.docs / "津贴.docx", {"word/document.xml":
            f'<w:document xmlns:w="{w}"><w:body><w:tbl>{table}</w:tbl></w:body></w:document>'})
        self.assertEqual(self.sync(extensions=[".docx"])["errors"], [])
        hit = self.lib.search("潜水员", [], 1)[0]
        self.assertIn("表 1", hit["location"])
        self.assertIn("第 2 行", hit["location"])
        self.assertIn("800 元", hit["text"])
        self.assertIn("每月津贴", hit["text"])
        self.assertNotIn("600 元", hit["text"])

    def test_excel_calendar_systems_and_number_formats(self):
        s = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
        r = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
        for filename, epoch, serial in [("常规", 0, 45292), ("苹果", 1, 43830)]:
            make_zip(self.docs / f"{filename}.xlsx", {
                "xl/workbook.xml": f'<workbook xmlns="{s}" xmlns:r="{r}"><workbookPr date1904="{epoch}"/><sheets><sheet name="指标" r:id="x"/></sheets></workbook>',
                "xl/_rels/workbook.xml.rels": '<Relationships><Relationship Id="x" Target="worksheets/sheet1.xml"/></Relationships>',
                "xl/styles.xml": f'<styleSheet xmlns="{s}"><numFmts><numFmt numFmtId="165" formatCode="yyyy年mm月dd日 hh:mm"/><numFmt numFmtId="166" formatCode="0.0%"/></numFmts><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="165"/><xf numFmtId="9"/><xf numFmtId="166"/></cellXfs></styleSheet>',
                "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{s}"><sheetData><row r="2"><c r="A2" t="inlineStr"><is><t>转化率{filename}</t></is></c><c r="B2" s="1"><v>{serial}</v></c><c r="C2" s="2"><v>{serial + 1.5}</v></c><c r="D2" s="3"><v>0.12</v></c><c r="E2" s="4"><v>0.125</v></c></row></sheetData></worksheet>'})
        self.assertEqual(self.sync(extensions=[".xlsx"])["errors"], [])
        hits = self.lib.search("转化率", [], 2)
        self.assertEqual(len(hits), 2)
        for hit in hits:
            self.assertIn("2024-01-01", hit["text"])
            self.assertIn("2024-01-02 12:00", hit["text"])
            self.assertIn("12%", hit["text"])
            self.assertIn("12.5%", hit["text"])


if __name__ == "__main__":
    unittest.main()
