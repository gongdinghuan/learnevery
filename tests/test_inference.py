import json
import tempfile
import unittest
from pathlib import Path

from inference import NO_EVIDENCE, CHAT_PROMPT, LocalWorker, Models, _weight, grounded_answer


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


class FakeStream:
    def __init__(self):
        self.written, self.closed = [], False

    def write(self, text):
        self.written.append(text)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class FakeChild:
    """Stands in for the model subprocess: answers 42, remembers being terminated."""
    def __init__(self):
        self.stdin = FakeStream()
        self.stdout = self
        self.terminated = False
        self.exit = None

    def readline(self):
        return json.dumps({"value": 42}) + "\n"

    def poll(self):
        return self.exit

    def terminate(self):
        self.terminated = True
        self.exit = 1

    def wait(self):
        return self.exit

    def close(self):   # stands in for the child's stdout pipe
        self.stdin.closed = True


class WorkerTests(unittest.TestCase):
    def worker(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        worker = LocalWorker(Path.cwd(), Path(folder.name), "embed")
        worker.process = child = FakeChild()
        return worker, child

    def test_request_sends_utf8_text_and_unloads_after_idle(self):
        worker, child = self.worker()
        self.assertEqual(worker.request(["你好，世界"]), 42)
        self.assertIn("你好，世界", child.stdin.written[0])
        self.assertNotIn("\\u", child.stdin.written[0])
        self.assertTrue(worker.timer.is_alive())
        worker._idle(worker.uses)            # the idle timer firing
        self.assertIsNone(worker.process)
        self.assertTrue(child.terminated and child.stdin.closed)
        self.assertFalse(worker.closed.is_set())   # reusable: the next request reloads it

    def test_stale_timer_leaves_a_reused_worker_alone(self):
        worker, child = self.worker()
        worker.request(["a"])
        worker._idle(worker.uses - 1)
        self.assertIs(worker.process, child)
        self.assertFalse(child.terminated)

    def test_abort_stops_only_a_worker_busy_with_a_request(self):
        worker, child = self.worker()
        worker.abort()
        self.assertFalse(child.terminated)  # idle: nothing was running
        with worker.requests:               # a request is in flight on another thread
            worker.abort()
        self.assertTrue(child.terminated)
        self.assertIsNone(worker.process)

    def test_evidence_is_trimmed_to_the_prompt_budget_dropping_the_weakest_first(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        models = Models(Path.cwd(), Path(folder.name))
        real = (models.chat, models.encoder)
        sent = []

        class Recorder:
            def request(self, payload):
                sent.append(payload)
                return {"claims": []}

        models.chat = Recorder()
        hits = [{"path": f"D:/docs/{i}.md", "location": f"第 {i} 段", "text": "条" * 600} for i in range(6)]
        question = "出差住宿费限额是多少？"
        models.answer(question, hits)
        content = sent[0][1]["content"]
        evidence = json.loads(content)["资料"]
        self.assertLess(len(evidence), 6)
        self.assertEqual([item["id"] for item in evidence], list(range(1, len(evidence) + 1)))
        self.assertLessEqual(_weight(content) + _weight(question), CHAT_PROMPT - 450)
        self.assertEqual([item["text"] for item in evidence], [hit["text"] for hit in hits[:len(evidence)]])
        for worker in real:
            worker.close()
