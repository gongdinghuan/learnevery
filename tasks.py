"""Long-running work: a goal is split into steps, executed one by one, and can be
paused, resumed and inspected later.

A task keeps its own step list in the store, so closing the window does not lose
the work: reopening the program shows the task with the steps that are done, the
one that is running and the findings collected so far. Every step answers with
citations, and the final report is assembled from the verified findings only.
"""

import json
import re
import time
from contextlib import closing
from pathlib import Path

from agent import AgenticRAG, Cancelled


class TaskRunner:
    """Executes the steps of a task one after another."""

    def __init__(self, library, models, memory, progress=None, cancelled=None):
        self.library = library
        self.models = models
        self.memory = memory
        self.progress = progress or (lambda message: None)
        self.cancelled = cancelled or (lambda: False)

    def plan_steps(self, goal, hint=""):
        """Ask the model to split the goal into concrete, searchable questions.

        The documents that are actually available are shown first, so the model
        asks about what the corpus may contain instead of inventing questions
        about topics that are not there (insurance, communication costs, ...).
        """
        available = self._corpus_hint(goal)
        instruction = ("把一个需要查资料的任务拆成 2 到 4 个可以分别检索的问题。"
                       "只输出 JSON：{\"steps\":[\"...\"]}。每一步要能独立用文档检索回答，"
                       "按执行顺序排列，不要写总目标本身。"
                       "只能问文档列表中可能出现的内容，不要问文档里明显没有的主题。")
        payload = {"目标": goal, "可用文档": available}
        if hint:
            payload["说明"] = hint
        reply = self.models.chat.request([{"role": "system", "content": instruction},
                                          {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                                         max_tokens=320, grammar=PLAN_STEPS_GRAMMAR)
        steps = [step.strip() for step in (reply.get("steps") or []) if isinstance(step, str) and step.strip()]
        return steps[:4]

    def _corpus_hint(self, goal):
        """The documents that look relevant to the goal, with their first lines."""
        try:
            with closing(self.library._connect()) as db:
                rows = db.execute(
                    "SELECT f.path, substr(c.text, 1, 60) FROM files f "
                    "JOIN chunks c ON c.file_id=f.id ORDER BY f.path LIMIT 400").fetchall()
        except Exception:
            return []
        seen, hints = set(), []
        for path, text in rows:
            name = Path(path).name
            if name in seen:
                continue
            seen.add(name)
            hints.append(f"- {name}：{(text or '').strip()[:40]}")
            if len(hints) >= 25:
                break
        return hints
    def run_step(self, step, conversation_id=None, previous=None):
        """Answer one step, using the conversation and the findings so far."""
        agent = AgenticRAG(self.library, self.models, memory=self.memory,
                           progress=self.progress, cancelled=self.cancelled)
        state = agent.run(step)
        if state.error:
            return {"question": step, "status": "failed", "answer": state.error, "citations": []}
        citations = []
        for claim in state.claims:
            number = claim.get("source")
            if isinstance(number, int) and 1 <= number <= len(state.hits):
                hit = state.hits[number - 1]
                citations.append({"path": hit["path"], "location": hit["location"],
                                  "quote": claim.get("quote", "")})
        return {"question": step, "status": "done", "answer": state.answer, "citations": citations,
                "claims": state.claims}

    def execute(self, task_id, conversation_id=None, resume=False):
        """Run the pending steps of a task. Returns the updated task record.

        The task is written back after every step, so an interrupted run keeps
        everything that was already done.
        """
        task = self.memory.task(task_id)
        if not task:
            raise ValueError("任务不存在")
        steps = task["steps"]
        findings = task["findings"]
        if not steps:
            steps = [{"question": s, "status": "pending", "answer": "", "citations": []}
                     for s in self.plan_steps(task["goal"])]
            self.memory.update_task(task_id, steps=steps)
        for index, step in enumerate(steps):
            if self.cancelled():
                self.memory.update_task(task_id, steps=steps, findings=findings, status="paused")
                raise Cancelled()
            if step.get("status") == "done" and resume:
                continue                      # already finished in an earlier session
            self.progress(f"步骤 {index + 1}/{len(steps)}：{step['question']}")
            try:
                result = self.run_step(step["question"], conversation_id)
            except Cancelled:
                self.memory.update_task(task_id, steps=steps, findings=findings, status="paused")
                raise
            steps[index] = result
            for citation in result.get("citations", []):
                entry = {"text": result["answer"], **citation}
                if entry not in findings:
                    findings.append(entry)
            self.memory.update_task(task_id, steps=steps, findings=findings)
            if self.memory is not None and conversation_id:
                self.memory.add_message(conversation_id, "user", step["question"])
                self.memory.add_message(conversation_id, "assistant", result["answer"],
                                        result.get("citations", []))
        self.memory.update_task(task_id, steps=steps, findings=findings, status="done")
        return self.report(task_id)

    def report(self, task_id):
        """Assemble the final answer from the verified findings only."""
        task = self.memory.task(task_id)
        if not task:
            raise ValueError("任务不存在")
        steps = task["steps"]
        done = [step for step in steps if step.get("status") == "done"]
        if not done:
            return "任务尚未完成任何步骤。"
        lines = []
        for index, step in enumerate(steps, 1):
            if step.get("status") != "done":
                lines.append(f"{index}. {step['question']}\n   （未完成）")
                continue
            citations = step.get("citations") or []
            # The answer already carries the source numbers of its own step.
            marks = "".join(f"[{number}]" for number in range(1, len(citations) + 1))
            answer = step["answer"]
            if marks and not re.search(r"\[\d+\]", answer):
                answer = f"{answer} {marks}"
            lines.append(f"{index}. {step['question']}\n   {answer}".rstrip())
        return "\n".join(lines)

    def citations(self, task_id):
        """All citations of a task, in step order, for the interface to show."""
        task = self.memory.task(task_id)
        if not task:
            return []
        result = []
        for step in task["steps"]:
            for citation in step.get("citations", []):
                result.append(citation)
        return result


PLAN_STEPS_GRAMMAR = r'''
root ::= "{" ws "\"steps\"" ws ":" ws "[" ws (string (ws "," ws string)*)? ws "]" ws "}"
string ::= "\"" ([^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
hex ::= [0-9a-fA-F]
ws ::= [ \t\n\r]*
'''.strip()
