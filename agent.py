"""A small graph-style orchestrator for agentic retrieval.

The structure follows the StateGraph model (LangGraph): nodes with typed state,
conditional edges, a step limit and a checkpoint trail. It is implemented here
instead of depending on LangGraph because that package drags in 37 modules
(langsmith, httpx, requests, websockets) that a fully offline application never
uses, and it adds no value to a single-user local pipeline.

The graph:

    plan -> retrieve -> grade -> (rewrite -> retrieve)* -> answer -> verify -> (repair)*

Every step appends to `trail`, so the interface can show what the agent did.
"""

from dataclasses import dataclass, field
import json
import re
import time


@dataclass
class AgentState:
    """Everything the nodes read and write."""
    question: str = ""
    sub_questions: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    attempts: int = 0
    rewrites: list = field(default_factory=list)
    claims: list = field(default_factory=list)
    answer: str = ""
    sufficient: bool = False
    retry_possible: bool = True
    gap: str = ""
    trail: list = field(default_factory=list)
    error: str = ""
    # multi-turn
    context: list = field(default_factory=list)      # previous turns of this conversation
    memories: list = field(default_factory=list)     # entries recalled from long-term memory
    resolved: str = ""                                # the question after resolving references
    # long-running task
    task: dict = field(default_factory=dict)         # task record when running one
    step_index: int = 0

    def note(self, node, detail, **extra):
        entry = {"node": node, "detail": detail, "at": time.monotonic()}
        entry.update(extra)
        self.trail.append(entry)
        return entry


@dataclass
class AgentResult:
    answer: str = ""
    hits: list = field(default_factory=list)
    trail: list = field(default_factory=list)
    rounds: int = 0
    rewrites: list = field(default_factory=list)
    error: str = ""
    sufficient: bool = False
    memories: list = field(default_factory=list)
    claims: list = field(default_factory=list)
    task: dict = field(default_factory=dict)

    def summary(self):
        lines = [f"检索轮次：{self.rounds}", f"查询改写：{len(self.rewrites)} 次"]
        if self.memories:
            lines.append(f"长期记忆：{len(self.memories)} 条")
        for entry in self.trail:
            lines.append(f"· {entry['node']}：{entry['detail']}")
        return "\n".join(lines)


class Cancelled(Exception):
    pass


def _similar(left, right):
    """True when two questions ask the same thing (shared characters dominate)."""
    def characters(text):
        return {char for char in text if not char.isspace() and char not in "，。？?！!：:、,."}
    first, second = characters(left), characters(right)
    if not first or not second:
        return False
    overlap = len(first & second) / min(len(first), len(second))
    return overlap >= 0.8


class AgenticRAG:
    """Runs the retrieval graph over a library and a local model."""

    MAX_ROUNDS = 2          # retrieve attempts per question
    MAX_REPAIRS = 1         # answer rewrites after a failed verification
    CANDIDATES = 8          # passages fetched per retrieval round
    MAX_MEMORIES = 5        # long-term facts handed to the model

    def __init__(self, library, models, memory=None, progress=None, cancelled=None):
        self.library = library
        self.models = models
        self.memory = memory
        self.progress = progress or (lambda message: None)
        self.cancelled = cancelled or (lambda: False)
        self.context = []      # previous turns of the conversation
        self.analysis = False  # answer with an analysis instead of a plain lookup

    def _check(self):
        if self.cancelled():
            raise Cancelled()

    def run(self, question, scope=None):
        """Answer the question; returns an AgentResult."""
        state = AgentState(question=question.strip(), context=list(self.context))
        try:
            self.progress("正在分析问题…")
            self._recall(state)
            self._resolve(state)
            self._plan(state)
            self._retrieve(state)
            self._grade(state)
            while not state.sufficient and state.retry_possible and state.attempts < self.MAX_ROUNDS:
                self._rewrite(state)
                self._retrieve(state)
                self._grade(state)
            if state.sufficient:
                self._answer(state)
                self._verify(state)
                repairs = 0
                while not state.error and repairs < self.MAX_REPAIRS and self._needs_repair(state):
                    repairs += 1
                    self._repair(state)
            if not state.answer:
                state.answer = self.models.no_evidence
            result = AgentResult(answer=state.answer, hits=state.hits, trail=state.trail,
                                 rounds=state.attempts, rewrites=state.rewrites,
                                 sufficient=state.sufficient, memories=state.memories,
                                 claims=state.claims)
            return result
        except Cancelled:
            return AgentResult(answer="", hits=state.hits, trail=state.trail, rounds=state.attempts)
        except Exception as exc:
            return AgentResult(answer="", hits=state.hits, trail=state.trail,
                               rounds=state.attempts, error=str(exc) or type(exc).__name__)

    # ---- nodes -----------------------------------------------------------

    def _recall(self, state):
        """Look up what is already known about this topic in long-term memory."""
        self._check()
        if self.memory is None:
            return
        try:
            found = self.memory.search(state.question, limit=self.MAX_MEMORIES,
                                       embed=self.models.embed)
        except Exception as exc:
            state.note("recall", f"记忆检索失败：{exc}")
            return
        # Only facts and previous answers are useful context; raw questions are not.
        useful = [entry for entry in found if entry["kind"] == "fact" or entry["role"] == "assistant"]
        state.memories = useful[:self.MAX_MEMORIES]
        if state.memories:
            state.note("recall", f"想起 {len(state.memories)} 条相关记忆", count=len(state.memories))
        else:
            state.note("recall", "没有找到相关记忆")

    def _resolve(self, state):
        """Rewrite a follow-up question into a standalone one."""
        self._check()
        question = state.question
        if not state.context:
            state.resolved = question
            return
        # Only questions that look like follow-ups need resolving.
        pronouns = ("它", "他", "她", "这个", "那个", "上述", "前面", "刚才", "还有", "继续", "以及")
        if not any(word in question for word in pronouns) and len(question) < 8:
            state.resolved = question
            return
        try:
            resolved = self.models.resolve(question, state.context)
        except Exception as exc:
            state.note("resolve", f"指代消解失败，按原问题处理：{exc}")
            state.resolved = question
            return
        resolved = (resolved or "").strip()
        if resolved and resolved != question:
            state.resolved = resolved
            state.note("resolve", f"结合上文理解为：{resolved}")
        else:
            state.resolved = question

    def _plan(self, state):
        """Split the question into sub-questions when it clearly asks several things.

        Splitting costs an extra retrieval and an extra answer per part, so it only
        happens when the question really contains several questions. A 4B model tends
        to over-split, so parts that repeat each other are merged back.
        """
        self._check()
        question = state.resolved or state.question
        state.sub_questions = [question]
        marks = len(re.findall(r"[？?]", question))
        parts = [part for part in re.split(r"[？?]", question) if len(part.strip()) >= 3]
        explicit = re.search(r"分别|各自|以及|和.+(?:是|为|有)", question)
        if marks < 2 and not explicit:
            state.note("plan", "单一问题，直接检索")
            return
        try:
            proposed = self.models.plan(question)
        except Exception as exc:
            state.note("plan", f"拆解失败，按单问题处理：{exc}")
            return
        proposed = [part.strip() for part in proposed if isinstance(part, str) and len(part.strip()) >= 3]
        if len(proposed) < 2:
            state.note("plan", "无需拆分，直接检索")
            return
        unique = []
        for part in proposed:
            if not any(_similar(part, seen) for seen in unique):
                unique.append(part)
        if len(unique) < 2:
            state.note("plan", "子问题重复，按单问题处理")
            return
        state.sub_questions = unique[:3]
        state.note("plan", f"拆分为 {len(state.sub_questions)} 个子问题", sub_questions=state.sub_questions)

    def _retrieve(self, state):
        self._check()
        self.progress("正在检索本地知识库…")
        hits = list(state.hits)          # keep what earlier rounds found
        seen = {(hit["path"], hit["location"]) for hit in hits}
        groups = []                       # one group per sub-question, so that a later
        for sub in state.sub_questions:  # sub-question is not cut off by the budget
            self._check()
            # A rewrite applies to the question as a whole; sub-questions keep their own wording.
            query = state.rewrites[-1] if (state.rewrites and len(state.sub_questions) == 1) else sub
            vector = self.models.query_vector(query)
            found = self.library.search(query, vector, limit=self.CANDIDATES)
            groups.append(found)
        for group in groups:
            for hit in group:
                key = (hit["path"], hit["location"])
                if key not in seen:
                    seen.add(key)
                    hits.append(hit)
        state.hits = hits
        state.attempts += 1
        state.note("retrieve", f"取回 {len(hits)} 个片段（第 {state.attempts} 轮）", count=len(hits))

    def _grade(self, state):
        """Ask the model whether the evidence is enough to answer.

        No cheap statistic can replace this: measured on the real corpus, the top
        cosine similarity of an unanswerable question (0.64) was higher than that of
        answerable ones (0.47-0.71), and BM25 scores did not separate them either.
        """
        self._check()
        if not state.hits:
            state.sufficient = False
            state.retry_possible = False
            state.note("grade", "没有取到片段，证据不足")
            return
        self.progress("正在评估证据是否充分…")
        verdict = self.models.grade(state.resolved or state.question, state.hits)
        state.sufficient = bool(verdict.get("sufficient"))
        state.retry_possible = True
        state.gap = verdict.get("reason", "") if not state.sufficient else ""
        reason = state.gap
        state.note("grade", f"{'证据充分' if state.sufficient else '证据不足'}：{reason}",
                   sufficient=state.sufficient)

    def _rewrite(self, state):
        self._check()
        self.progress("证据不足，正在改写查询…")
        query = self.models.rewrite(state.resolved or state.question, state.hits, state.gap)
        state.rewrites.append(query)
        state.note("rewrite", f"改写为：{query}")

    def _answer(self, state):
        self._check()
        self.progress("正在根据原文生成回答…")
        state.answer = self.models.answer(state.resolved or state.question, state.hits,
                                           memories=state.memories, analysis=self.analysis)
        state.claims = self.models.last_claims
        state.note("answer", f"生成 {len(state.claims)} 条结论")

    def _verify(self, state):
        """Check every citation against the original text."""
        self._check()
        problems = self.models.verify_claims(state.claims, state.hits)
        state.error = "; ".join(problems) if problems else ""
        state.note("verify", "引文校验通过" if not problems else f"校验问题：{state.error}",
                   problems=problems)

    def _needs_repair(self, state):
        return bool(state.error)

    def _repair(self, state):
        self._check()
        self.progress("引文校验未通过，正在修正…")
        fixed = self.models.repair(state.resolved or state.question, state.hits, state.error)
        if fixed:
            state.answer = fixed
            state.claims = self.models.last_claims
            state.error = ""
            state.note("repair", "已用修正后的引文重新作答")
        else:
            state.answer = self.models.no_evidence
            state.note("repair", "无法修正，改为无证据回答")
