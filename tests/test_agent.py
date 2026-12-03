import unittest

from agent import AgenticRAG, Cancelled


class FakeModels:
    """Stands in for the local model: scripted answers per node."""
    def __init__(self, plan=None, grades=None, rewrites=None, claims=None, repair=None, resolved=None):
        self.plan_result = plan
        self.grades = list(grades or [])
        self.rewrites = list(rewrites or [])
        self.claims = list(claims or [])
        self.repair_result = repair
        self.resolved = resolved
        self.calls = []
        self.rewrite_reasons = []
        self.analysis_flags = []
        self.last_claims = []
        self.no_evidence = "没有证据。"

    def plan(self, question):
        self.calls.append("plan")
        return self.plan_result or []

    def resolve(self, question, context):
        self.calls.append("resolve")
        return self.resolved or question

    def query_vector(self, question):
        self.calls.append("query:" + question)
        return [1.0, 0.0]

    def grade(self, question, hits):
        self.calls.append("grade")
        value = self.grades.pop(0) if self.grades else {"sufficient": True, "reason": "ok"}
        return value

    def rewrite(self, question, hits, reason=""):
        self.calls.append("rewrite")
        self.rewrite_reasons.append(reason)
        return self.rewrites.pop(0) if self.rewrites else question

    def answer(self, question, hits, memories=None, analysis=False):
        self.calls.append("answer")
        self.analysis_flags.append(analysis)
        self.last_claims = self.claims.pop(0) if self.claims else []
        return "答案：" + question

    def verify_claims(self, claims, hits):
        self.calls.append("verify")
        return []

    def repair(self, question, hits, problem):
        self.calls.append("repair")
        self.last_claims = self.claims.pop(0) if self.claims else []
        return self.repair_result or "修正后的答案"


class FakeLibrary:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def search(self, question, vector, limit=8):
        self.calls.append(question)
        return self.pages.get(question, [])


def hits(count=1, text="原文片段", tag="", lexical=1):
    return [{"path": f"D:/docs/{tag}{i}.md", "location": f"第 {i} 段", "text": text, "score": 0.5,
             "cosine": 0.5, "keyword": True, "best_cosine": 0.5}
            for i in range(1, count + 1)]


class AgentTests(unittest.TestCase):
    def test_single_question_retrieves_once_and_answers(self):
        models = FakeModels()
        library = FakeLibrary({"问题": hits(2)})
        result = AgenticRAG(library, models).run("问题")
        self.assertEqual(result.answer, "答案：问题")
        self.assertEqual(len(result.hits), 2)
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.rewrites, [])
        self.assertEqual([entry["node"] for entry in result.trail],
                         ["plan", "retrieve", "grade", "answer", "verify"])
        self.assertIn("检索轮次：1", result.summary())

    def test_insufficient_evidence_triggers_a_rewrite_and_a_second_round(self):
        models = FakeModels(grades=[{"sufficient": False, "reason": "缺少年份"},
                                     {"sufficient": True, "reason": "找到了"}],
                            rewrites=["年份是2024吗"])
        library = FakeLibrary({"问题": hits(1, tag="a-"), "年份是2024吗": hits(3, tag="b-")})
        result = AgenticRAG(library, models).run("问题")
        self.assertEqual(result.rounds, 2)
        self.assertEqual(result.rewrites, ["年份是2024吗"])
        self.assertTrue(result.sufficient)
        self.assertEqual(len(result.hits), 4)          # 3 from the rewrite, 1 from the first round
        self.assertIn("rewrite", [entry["node"] for entry in result.trail])
        self.assertEqual(models.rewrite_reasons, ["缺少年份"])   # the gap is passed to the rewriter

    def test_retrieval_stops_after_the_round_limit(self):
        models = FakeModels(grades=[{"sufficient": False, "reason": "a"},
                                     {"sufficient": False, "reason": "b"},
                                     {"sufficient": False, "reason": "c"}],
                            rewrites=["再查一次"])
        library = FakeLibrary({"问题": hits(1), "再查一次": hits(1)})
        result = AgenticRAG(library, models).run("问题")
        self.assertEqual(result.rounds, AgenticRAG.MAX_ROUNDS)
        self.assertEqual(len(result.rewrites), 1)       # no rewrite after the last round
        self.assertFalse(result.sufficient)
        self.assertEqual(result.answer, "没有证据。")

    def test_plan_splits_a_multi_part_question_into_sub_questions(self):
        models = FakeModels(plan=["第一问", "第二问"])
        library = FakeLibrary({"第一问": hits(1, tag="a-"), "第二问": hits(1, tag="b-")})
        result = AgenticRAG(library, models).run("第一问和第二问分别是什么")
        self.assertEqual(library.calls, ["第一问", "第二问"])
        self.assertEqual(len(result.hits), 2)

    def test_cancellation_stops_the_run(self):
        models = FakeModels()
        library = FakeLibrary({"问题": hits(1)})
        agent = AgenticRAG(library, models, cancelled=lambda: True)
        result = agent.run("问题")
        self.assertEqual(result.answer, "")
        self.assertEqual(models.calls, [])

    def test_no_hits_at_all_stops_without_a_rewrite(self):
        """Nothing retrieved: a rewrite cannot produce evidence either."""
        models = FakeModels(grades=[{"sufficient": False, "reason": "未提及"}], rewrites=["不该被调用"])
        library = FakeLibrary({})
        result = AgenticRAG(library, models).run("问题")
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.rewrites, [])
        self.assertNotIn("rewrite", [entry["node"] for entry in result.trail])
        self.assertFalse(result.sufficient)

    def test_model_failure_is_reported_not_raised(self):
        class Broken(FakeModels):
            def grade(self, question, hits):
                raise RuntimeError("模型崩溃")
        library = FakeLibrary({"问题": hits(1)})
        result = AgenticRAG(library, Broken()).run("问题")
        self.assertTrue(result.error)
        self.assertIn("模型崩溃", result.error)


if __name__ == "__main__":
    unittest.main()
