"""Build a portable ZIP from verified local dependencies; never include user data."""

from pathlib import Path
import hashlib
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import sys


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "runtime/python/python.exe", "runtime/python/pythonw.exe",
    "runtime/llama/llama.dll", "runtime/llama/ggml-cuda.dll", "models/chat.gguf", "models/embed.gguf",
    "Start.cmd", "app.py", "inference.py", "native_worker.py", "library.py", "vector_index.py", "agent.py",
    "memory.py", "tasks.py", "desktop.py", "README.md", "THIRD-PARTY-NOTICES.md",
)


def main():
    missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
    if missing:
        sys.exit("缺少离线包文件：" + ", ".join(missing))
    expected_hashes = {"chat": "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
                       "embed": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"}
    for name, expected in expected_hashes.items():
        with (ROOT / "models" / f"{name}.gguf").open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != expected:
                sys.exit(f"{name} 模型 SHA-256 校验失败")
    subprocess.run([str(ROOT / REQUIRED[0]), "-E", "-s", "-c",
                    "import numpy,pypdf,tkinter,sqlite3,faiss,packaging; "
                    "sqlite3.connect(':memory:').execute('create virtual table t using fts5(x)'); "
                    "i = faiss.IndexHNSWFlat(8, 4); i.add(numpy.zeros((3, 8), dtype='float32')); i.search(numpy.zeros((1, 8), dtype='float32'), 2)"],
                   check=True)
    output = ROOT / "dist" / "LearnEvery-Windows-x64.zip"
    output.parent.mkdir(exist_ok=True)
    pending = output.with_suffix(".partial")
    files = {ROOT / name for name in REQUIRED}
    for directory in ("runtime", "models", "licenses", "examples"):
        files.update(path for path in (ROOT / directory).rglob("*") if path.is_file()
                     and "__pycache__" not in path.parts and path.suffix.lower() not in {".pyc", ".part", ".partial"})
    files.update((ROOT / "tools").glob("*.py"))
    files.update((ROOT / "tests").glob("test_*.py"))
    # Only the inference libraries are needed. Distribute a runtime with no server or RPC plugin.
    files = {path for path in files if not (
        path.parent == ROOT / "runtime" / "llama" and
        (path.suffix == ".exe" or path.name in {"ggml-rpc.dll", "llama-server-impl.dll", "llama-common.dll", "mtmd.dll"})
    )}
    # The portable interpreter may also contain development tools or unrelated packages.
    sites = ROOT / "runtime" / "python" / "Lib" / "site-packages"
    files = {path for path in files if not path.is_relative_to(sites)
             or path.relative_to(sites).parts[0].startswith(("numpy", "pypdf", "faiss", "packaging"))}
    for notice in ROOT.glob("*NOTICE*"):
        files.add(notice)
    for path in (ROOT / "docs").glob("evaluation*.json"):
        files.add(path)
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for file in sorted(files):
            archive.write(file, "LearnEvery/" + file.relative_to(ROOT).as_posix(),
                          compress_type=ZIP_STORED if file.suffix == ".gguf" else ZIP_DEFLATED)
    with ZipFile(pending) as archive:
        damaged = archive.testzip()
        if damaged:
            sys.exit(f"压缩包校验失败：{damaged}")
    pending.replace(output)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
