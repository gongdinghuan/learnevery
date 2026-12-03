"""Measure a real offline round trip in a disposable library."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import Models, NO_EVIDENCE
from library import Library
from agent import AgenticRAG


DOCUMENTS = {
    "差旅细则.md": "员工出差期间，住宿费限额为每人每晚 480 元。超额部分由员工自行承担。",
    "会务制度.txt": "会议场地租赁上限为每日 1800 元。内部培训需提前五天预约场地。",
    "仓库清单.csv": "设备编号,存放地点,责任人\nAC-771,松风库房,林青\nAC-717,北岸仓库,徐文",
    "休假规定.txt": "陪护假为三个工作日。员工在系统中向直属主管提交申请。",
    "研发纪要.md": "远帆项目的交付负责人是顾宁。试运行地点选在梧桐园区。",
    "归档说明.txt": "合同电子档应保存八年。归档时需要保留签署日期和合同编号。",
}
CASES = [
    ("出差住宾馆，每个人一晚最多能报多少钱？", "差旅细则.md", "480"),
    ("AC-771 这台设备归谁管？", "仓库清单.csv", "林青"),
    ("远帆项目在哪儿试运行？", "研发纪要.md", "梧桐园区"),
    ("订内部培训的场地需要提前多久？", "会务制度.txt", "五"),
    ("合同电子版要存多久？", "归档说明.txt", "八"),
    ("公司给员工的餐补每天多少元？", None, None),
    ("AC-771 的购买价格是多少？", None, None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--agent", action="store_true",
                        help="run the questions through the agentic retrieval graph")
    args = parser.parse_args()
    def local_only(event, arguments):
        if event in {"socket.connect", "socket.bind", "socket.getaddrinfo"}:
            raise PermissionError("离线验证禁止创建网络连接、监听或解析域名")
    sys.addaudithook(local_only)
    with tempfile.TemporaryDirectory(prefix="learnevery-eval-") as temp:
        base = Path(temp)
        inputs = base / "documents"
        inputs.mkdir()
        for filename, content in DOCUMENTS.items():
            (inputs / filename).write_text(content, encoding="utf-8")
        library = Library(base / "test.sqlite3")
        models = Models(ROOT, base)
        results = []
        try:
            start = time.perf_counter()
            sync = library.sync([str(inputs)], [".txt", ".csv", ".md"], models.embed,
                                lambda msg: None, lambda: False)
            elapsed = time.perf_counter() - start
            if sync["errors"] or sync["files"] != len(DOCUMENTS):
                raise RuntimeError(f"索引未完整构建：{sync}")
            for question, expected_file, expected_text in CASES:
                start = time.perf_counter()
                if args.agent:
                    result = AgenticRAG(library, models).run(question)
                    hits = result.hits[:5]
                    answer = result.answer
                    trail = result.summary()
                    rounds = result.rounds
                else:
                    hits = library.search(question, models.query_vector(question), limit=5)
                    answer = models.answer(question, hits)
                    trail, rounds = "", 0
                names = [Path(hit["path"]).name for hit in hits]
                relevant = expected_file in names
                cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
                cites_expected = any(1 <= i <= len(names) and names[i - 1] == expected_file for i in cited)
                correct = ((expected_text in answer and cites_expected) if relevant
                           else (expected_file is None and answer == NO_EVIDENCE))
                results.append({"question": question, "expected_file": expected_file,
                                "expected_text": expected_text, "ranked_files": names,
                                "answer": answer, "passed": correct, "rounds": rounds,
                                "trail": trail,
                                "seconds": round(time.perf_counter() - start, 3)})
                print(question, answer, flush=True)
        finally:
            models.close()
        report = {"fixture": "中文合成冒烟样例，仅用于回归检查", "mode": "agent" if args.agent else "direct",
                  "file_count": sync["files"], "chunks": sync["chunks"], "index_seconds": round(elapsed, 3),
                  "passed": sum(row["passed"] for row in results), "questions": results}
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{report['passed']}/{len(CASES)}")
        return int(report["passed"] != len(CASES))


if __name__ == "__main__":
    sys.exit(main())
