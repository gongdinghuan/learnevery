import unittest

from inference import NO_EVIDENCE, grounded_answer


class CitationTests(unittest.TestCase):
    hits = [{"text": "上海市内住宿费上限为每人每晚 480 元。"}]

    def test_cites_existing_quote(self):
        claim = {"answer": "每人每晚 480 元。", "source": 1, "quote": "每人每晚 480 元"}
        self.assertEqual(grounded_answer([claim], self.hits), "每人每晚 480 元。[1]")

    def test_abstains_on_invented_quote_source_or_number(self):
        for source, quote, answer in [(2, "住宿费", "住宿费"), (1, "无需审批", "无需审批"),
                                      (1, "每人每晚 480 元", "每晚 680 元。")]:
            with self.subTest(source=source, quote=quote):
                claim = {"answer": answer, "source": source, "quote": quote}
                self.assertEqual(grounded_answer([claim], self.hits), NO_EVIDENCE)

    def test_empty_knowledge(self):
        self.assertEqual(grounded_answer([], []), NO_EVIDENCE)
