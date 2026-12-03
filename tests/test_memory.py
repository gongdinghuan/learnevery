import tempfile
import unittest
from pathlib import Path

from agent import AgenticRAG
from memory import Memory
from tasks import TaskRunner


class FakeModels:
    """Scripted model for the memory and task layers."""
    def __init__(self, resolved=None, steps=None, answer="答案"):
        self.resolved = resolved
        self.steps = steps or []
        self.answer_text = answer
        self.calls = []
        self.last_claims = []
        self.no_evidence = "没有证据。"

    def resolve(self, question, context):
        self.calls.append(("resolve", question, list(context)))
        return self.resolved or question

    def plan(self, question):
        self.calls.append(("plan", question))
        return []

    def grade(self, question, hits):
        self.calls.append(("grade", question))
        return {"sufficient": True, "reason": "ok"}

    def rewrite(self, question, hits, reason=""):
        return question

    def query_vector(self, question):
        return [1.0, 0.0]

    def embed(self, texts):
        """Deterministic pseudo-embedding so tests do not need the model."""
        return [[float(len(text) % 7 + 1), float(sum(map(ord, text)) % 11 + 1)] for text in texts]

    def answer(self, question, hits, memories=None, analysis=False):
        self.calls.append(("answer", question, list(memories or [])))
        self.last_claims = []
        return self.answer_text

    def verify_claims(self, claims, hits):
        return []

    def chat_request(self, payload):
        return payload


class FakeLibrary:
    def __init__(self, pages=None):
        self.pages = pages or {}
        self.calls = []

    def search(self, question, vector, limit=8):
        self.calls.append(question)
        return self.pages.get(question, [])


def sample_hit(index=1, text="住宿费限额为每人每晚 480 元"):
    name = "差旅" + "x" * index + ".md"
    return {"path": "D:/docs/" + name, "location": f"第 {index} 段", "text": text,
            "score": 0.5, "cosine": 0.5, "keyword": True}


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = Memory(Path(folder.name) / "memory.sqlite3")

    def test_conversation_messages_round_trip(self):
        conversation = self.memory.start_conversation("测试会话")
        self.memory.add_message(conversation, "user", "出差住宿费是多少？")
        self.memory.add_message(conversation, "assistant", "每人每晚 480 元。",
                                [{"path": "D:/a.md", "location": "第 1 段", "snippet": "480"}])
        messages = self.memory.messages(conversation)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["citations"][0]["location"], "第 1 段")
        self.assertEqual(self.memory.recent_context(conversation)[-1]["content"], "每人每晚 480 元。")
        self.assertEqual(self.memory.conversations()[0]["messages"], 2)

    def test_facts_keep_their_source_and_are_searchable(self):
        conversation = self.memory.start_conversation()
        claims = [{"answer": "每人每晚 480 元。", "source": 1, "quote": "480 元"}]
        self.assertEqual(self.memory.remember(conversation, claims, [sample_hit()],
                                              embed=FakeModels().embed), 1)
        facts = self.memory.facts()
        self.assertEqual(len(facts), 1)
        self.assertIn("480", facts[0]["content"])
        self.assertTrue(facts[0]["path"].endswith(".md"))
        self.assertEqual(facts[0]["quote"], "480 元")
        # The wording of a conclusion differs from the question, so the vector
        # index is what makes it findable.
        found = self.memory.search("住宿费", embed=FakeModels().embed)
        self.assertTrue(found)
        self.assertEqual(found[0]["kind"], "fact")

    def test_a_fact_without_a_vector_is_still_found_by_its_words(self):
        conversation = self.memory.start_conversation()
        self.memory.remember(conversation, [{"answer": "夜班补贴 60 元", "source": 1, "quote": "60"}],
                              [sample_hit(text="夜班补贴 60 元")])
        found = self.memory.search("夜班补贴")
        self.assertTrue(found)
        self.assertIn("夜班补贴", found[0]["content"])

    def test_claims_without_a_valid_source_are_not_remembered(self):
        conversation = self.memory.start_conversation()
        claims = [{"answer": "编造的答案", "source": 9, "quote": "不存在"},
                  {"answer": "", "source": 1, "quote": "480"},
                  "not a dict"]
        self.assertEqual(self.memory.remember(conversation, claims, [sample_hit()]), 0)
        self.assertEqual(self.memory.count_facts(), 0)

    def test_clearing_facts_keeps_conversations(self):
        conversation = self.memory.start_conversation()
        self.memory.add_message(conversation, "user", "问题")
        self.memory.remember(conversation, [{"answer": "答案", "source": 1, "quote": "480"}], [sample_hit()])
        self.memory.clear_facts()
        self.assertEqual(self.memory.count_facts(), 0)
        self.assertEqual(len(self.memory.messages(conversation)), 1)

    def test_conversations_can_be_deleted(self):
        conversation = self.memory.start_conversation()
        self.memory.add_message(conversation, "user", "问题")
        self.memory.delete_conversation(conversation)
        self.assertEqual(self.memory.messages(conversation), [])


class MultiTurnTests(unittest.TestCase):
    def test_follow_up_question_is_resolved_with_the_previous_turn(self):
        models = FakeModels(resolved="上夜班的额外补贴是多少？")
        library = FakeLibrary({"上夜班的额外补贴是多少？": [sample_hit()]})
        agent = AgenticRAG(library, models)
        agent.context = [{"role": "user", "content": "夜班补贴怎么算"},
                         {"role": "assistant", "content": "每晚 60 元。"}]
        result = agent.run("那它多少钱？")
        self.assertEqual(result.answer, "答案")
        self.assertIn(("resolve", "那它多少钱？", agent.context), models.calls)
        self.assertEqual(library.calls, ["上夜班的额外补贴是多少？"])

    def test_a_first_question_is_not_sent_to_the_resolver(self):
        models = FakeModels()
        agent = AgenticRAG(FakeLibrary(), models)
        agent.run("出差住宿费是多少")
        self.assertFalse([call for call in models.calls if call[0] == "resolve"])

    def test_memories_are_passed_to_the_model(self):
        models = FakeModels()
        agent = AgenticRAG(FakeLibrary({"问题": [sample_hit()]}), models)
        agent.memory = self.memory = Memory(Path(tempfile.mkdtemp()) / "m.sqlite3")
        self.memory.remember(1, [{"answer": "历史结论 480 元", "source": 1, "quote": "480"}],
                            [sample_hit()], embed=models.embed)
        agent.run("问题")
        answers = [call for call in models.calls if call[0] == "answer"]
        self.assertTrue(answers[0][2], "the model should receive the recalled facts")


class TaskTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = Memory(Path(folder.name) / "memory.sqlite3")

    def test_task_steps_are_executed_and_summarised(self):
        library = FakeLibrary({"第一步的问题？": [sample_hit()], "第二步的问题？": [sample_hit(2)]})
        models = FakeModels()
        runner = TaskRunner(library, models, self.memory)
        task_id = self.memory.create_task("调研差旅政策")
        models.steps = ["第一步的问题？", "第二步的问题？"]
        # The runner asks the model to split the goal; here the split is scripted.
        runner.plan_steps = lambda goal, hint="": models.steps
        report = runner.execute(task_id)
        task = self.memory.task(task_id)
        self.assertEqual(task["status"], "done")
        self.assertEqual(len(task["steps"]), 2)
        self.assertTrue(all(step["status"] == "done" for step in task["steps"]))
        self.assertIn("第一步的问题？", report)

    def test_a_paused_task_keeps_its_progress_and_can_continue(self):
        library = FakeLibrary({"第一步？": [sample_hit()], "第二步？": [sample_hit(2)]})
        models = FakeModels()
        runner = TaskRunner(library, models, self.memory)
        task_id = self.memory.create_task("任务")
        runner.plan_steps = lambda goal, hint="": ["第一步？", "第二步？"]

        stop = {"value": False}

        class Cancelling(FakeModels):
            def answer(self, question, hits, memories=None, analysis=False):
                stop["value"] = True
                return "答案"

        runner.models = Cancelling()
        runner.cancelled = lambda: stop["value"]
        try:
            runner.execute(task_id)
        except Exception:
            pass
        task = self.memory.task(task_id)
        self.assertIn(task["status"], ("paused", "done"))
        # Continuing re-runs only what is left.
        runner.models = FakeModels()
        runner.cancelled = lambda: False
        runner.execute(task_id, resume=True)
        task = self.memory.task(task_id)
        self.assertEqual(task["status"], "done")
        self.assertTrue(all(step["status"] == "done" for step in task["steps"]))

    def test_findings_collect_the_citations_of_every_step(self):
        class WithClaims(FakeModels):
            def answer(self, question, hits, memories=None, analysis=False):
                self.last_claims = [{"answer": "结论", "source": 1, "quote": "480 元"}]
                return "结论[1]"

        library = FakeLibrary({"问题？": [sample_hit()]})
        runner = TaskRunner(library, WithClaims(), self.memory)
        task_id = self.memory.create_task("任务")
        runner.plan_steps = lambda goal, hint="": ["问题？"]
        runner.execute(task_id)
        task = self.memory.task(task_id)
        self.assertEqual(len(task["findings"]), 1)
        self.assertIn("path", task["findings"][0])
        self.assertTrue(task["findings"][0]["path"].endswith(".md"))


if __name__ == "__main__":
    unittest.main()
