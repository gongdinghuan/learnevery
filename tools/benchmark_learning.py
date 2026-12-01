"""Time first import, a small edit and a no-change scan with the real local encoder."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import Models
from library import Library


def measure():
    with tempfile.TemporaryDirectory(prefix="learnevery-speed-") as folder:
        base = Path(folder)
        docs = base / "资料"
        docs.mkdir()
        for i in range(12):
            rows = ["设备编号,存放地点,报修联系人"] + [
                f"LT-{i:02}-{n:03},场区{i+1}仓库{n+1},维修组{(i+n)%9+1}" for n in range(40)
            ]
            (docs / f"设备{i}.csv").write_text("\n".join(rows), encoding="utf8")
        library = Library(base / "kb.sqlite")
        models = Models(ROOT, base)
        def scan():
            start = perf_counter()
            result = library.sync([str(docs)], [".csv"], models.embed, lambda _: None, lambda: False)
            assert not result["errors"] and result["chunks"] == 492, result
            return round(perf_counter() - start, 4)
        try:
            first = scan()
            file = docs / "设备3.csv"
            file.write_text(file.read_text(encoding="utf8").replace("LT-03-039", "LT-03-099"), encoding="utf8")
            changed = scan()
            unchanged = scan()
        finally:
            models.close()
        return dict(first=first, changed=changed, unchanged=unchanged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = [measure() for _ in range(args.runs)]
    report = {"files": 12, "chunks": 492, "runs": runs,
              "median_seconds": {k: statistics.median(r[k] for r in runs) for k in runs[0]}}
    body = json.dumps(report, indent=2)
    print(body)
    if args.output:
        args.output.write_text(body, encoding="utf8")
