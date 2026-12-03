"""Approximate nearest-neighbour search over chunk vectors (faiss HNSW).

SQLite stays the single source of truth. A base index is built once by streaming
every vector from the database, then memory-mapped and never modified. Chunks
indexed later are scored exactly from a small in-memory overlay, and deleted
chunks are excluded through an faiss ID selector. Tombstones and the overlay are
*derived* from SQLite at startup (set differences of chunk ids), so no change log
has to be persisted and a crash cannot leave the index inconsistent: the worst
case is a rebuild.
"""

import gc
import json
import os
import shutil
import threading
from pathlib import Path

import numpy as np

try:
    import faiss
except ImportError:  # pragma: no cover - the offline package ships faiss
    faiss = None

FORMAT = 1
LINKS = 16              # HNSW graph links per node
EF_CONSTRUCTION = 200
EF_SEARCH = 512        # beam width per query: id-recall@32 0.90 at 0.9 ms on 1.23M vectors (128 -> 0.82, 1024 -> 0.94)
BUILD_THREADS = max(1, (os.cpu_count() or 2) - 2)   # leave two cores to the interface and the models during the build
REBUILD_FRACTION = 0.05  # rebuild the base once overlay + tombstones exceed this share
MIN_ROWS = 50_000       # below this an exact scan already takes a few milliseconds
PAGE = 16384


class _Cancelled(Exception):
    pass


def _unlink(path):
    try:
        path.unlink()
    except OSError:
        pass   # still memory-mapped by a previous index; swept on the next start




def _fetch(db, chunk_ids):
    """Vectors of the given ids, in the given order, as a float32 matrix."""
    vectors = {}
    chunk_ids = list(chunk_ids)
    for start in range(0, len(chunk_ids), 500):
        part = chunk_ids[start:start + 500]
        vectors.update(db.execute("SELECT id,vector FROM chunks WHERE id IN ("
                                 + ",".join("?" * len(part)) + ")", part))
    raw = b"".join(vectors[chunk_id] for chunk_id in chunk_ids)
    return np.frombuffer(raw, dtype="<f4").reshape(len(chunk_ids), -1)


class AnnIndex:
    """Base index (memory-mapped) + tombstones + exact overlay."""

    def __init__(self, folder, dimension):
        self.folder = Path(folder)
        self.dimension = dimension
        self.generation = 0
        self.index = None
        self.ids = None                      # int64, ascending: base position -> chunk id
        self.dead = set()                    # chunk ids still in the base but no longer in SQLite
        self.overlay_ids = np.empty(0, dtype=np.int64)
        self.overlay = np.empty((0, dimension), dtype="<f4")
        self._selector = None

    @property
    def base_path(self):
        return self.folder / f"base-{self.generation}.faiss"

    @property
    def ids_path(self):
        return self.folder / f"ids-{self.generation}.npy"

    @property
    def meta_path(self):
        return self.folder / "meta.json"

    def close(self):
        """Release the memory maps so Windows can delete or replace the files."""
        ids, index, self.ids, self.index = self.ids, self.index, None, None
        if ids is not None and getattr(ids, "_mmap", None) is not None:
            ids._mmap.close()
        self._selector = None
        del index
        gc.collect()   # faiss unmaps the base once its index object is gone

    @classmethod
    def open(cls, folder, dimension):
        """Load a complete base, or None when it is missing, stale or damaged."""
        folder = Path(folder)
        if faiss is None or not (folder / "meta.json").exists():
            return None
        try:
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta["format"] != FORMAT or meta["dimension"] != dimension:
                return None
            ann = cls(folder, dimension)
            ann.generation = int(meta["generation"])
            ids = np.load(ann.ids_path, mmap_mode="r", allow_pickle=False)
            index = faiss.read_index(str(ann.base_path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
            if len(ids) != meta["count"] or index.d != dimension or index.ntotal != meta["count"]:
                ann.close()
                return None
        except (OSError, ValueError, KeyError, RuntimeError, AttributeError):
            return None
        ann.index, ann.ids = index, ids
        index.hnsw.efSearch = EF_SEARCH
        ann.sweep()
        return ann

    def sweep(self):
        """Delete files of older generations; files still mapped elsewhere are left alone."""
        for path in self.folder.glob("base-*.faiss"):
            if path != self.base_path:
                _unlink(path)
        for path in self.folder.glob("ids-*.npy"):
            if path != self.ids_path:
                _unlink(path)
        shutil.rmtree(self.folder / "staging", ignore_errors=True)

    def _in_base(self, chunk_ids):
        chunk_ids = np.asarray(sorted(set(chunk_ids)), dtype=np.int64)
        if not len(chunk_ids):
            return chunk_ids
        positions = np.searchsorted(self.ids, chunk_ids)
        positions = np.minimum(positions, len(self.ids) - 1)
        return chunk_ids[np.asarray(self.ids[positions]) == chunk_ids]

    def reconcile(self, db):
        """Derive tombstones and the overlay from the live database.

        Only called when the base and the database disagree (a foreign index file
        or a database that was changed by another program). A full scan of 1.2M
        chunk ids costs about 40 s, so the normal startup path does not use it.
        """
        live = np.fromiter((row[0] for row in db.execute(
            "SELECT rowid FROM chunks INDEXED BY chunks_by_file")), dtype=np.int64)
        live.sort()
        base = np.asarray(self.ids)
        in_base = np.isin(live, base, assume_unique=True)
        self.dead = set(np.setdiff1d(base, live, assume_unique=True).tolist())
        self._selector = None
        self.overlay_ids = live[~in_base]
        self.overlay = (_fetch(db, self.overlay_ids.tolist()) if len(self.overlay_ids)
                        else np.empty((0, self.dimension), dtype="<f4"))

    def verify(self, db):
        """Re-derive tombstones and the overlay from the database, cheaply.

        Chunk ids are allocated in ascending order, so the rows the base does not
        know about are exactly those with an id above the base maximum. Deleted
        rows are listed in the ann_dead table. Scanning the whole chunk table
        (1.2M rows, ~40 s) is therefore unnecessary.
        """
        base = np.asarray(self.ids)
        if not len(base):
            return False
        highest = int(base[-1])
        dead = {row[0] for row in db.execute("SELECT chunk_id FROM ann_dead")}
        extra = [row[0] for row in db.execute(
            "SELECT id FROM chunks WHERE id>? ORDER BY id", (highest,))]
        self.dead = {chunk_id for chunk_id in dead if chunk_id in set(base.tolist())}
        self._selector = None
        self.overlay_ids = np.asarray(extra, dtype=np.int64)
        self.overlay = (_fetch(db, extra) if extra
                        else np.empty((0, self.dimension), dtype="<f4"))
        return True

    def change(self, db, removed, added):
        """Apply one committed library change to the in-memory structures."""
        added = list(added)
        if removed:
            removed = set(removed)
            gone = self._in_base(removed)
            if len(gone):
                self.dead.update(gone.tolist())
                self._selector = None
            if not added or removed - set(added):
                keep = ~np.isin(self.overlay_ids, np.fromiter(removed, dtype=np.int64))
                self.overlay_ids, self.overlay = self.overlay_ids[keep], self.overlay[keep]
        if added:
            if len(self.overlay_ids):   # a re-added id replaces its overlay row
                keep = ~np.isin(self.overlay_ids, np.asarray(added, dtype=np.int64))
                self.overlay_ids, self.overlay = self.overlay_ids[keep], self.overlay[keep]
            self.overlay_ids = np.concatenate((self.overlay_ids, np.asarray(added, dtype=np.int64)))
            self.overlay = np.concatenate((self.overlay, _fetch(db, added)))

    def needs_rebuild(self):
        return (len(self.overlay_ids) + len(self.dead)) > REBUILD_FRACTION * max(1, len(self.ids))

    def search(self, query, k):
        """Up to k live chunks as [(chunk_id, cosine)], best first."""
        if self._selector is None and self.dead:
            self._selector = faiss.IDSelectorNot(faiss.IDSelectorBatch(
                np.asarray(sorted(self.dead), dtype="int64")))
        params = faiss.SearchParametersHNSW(sel=self._selector) if self._selector is not None else None
        scores, labels = self.index.search(np.asarray(query, dtype=np.float32)[None, :], k + 16, params=params)
        # Unit vectors: squared L2 distance -> cosine, clamped against float rounding.
        cosines = np.clip(1.0 - scores / 2.0, -1.0, 1.0)
        hits = [(int(self.ids[position]), float(cosine))
                for position, cosine in zip(labels[0], cosines[0]) if position >= 0 and cosine > 0]
        if len(self.overlay_ids):
            similarity = self.overlay @ np.asarray(query, dtype=np.float32)
            top = np.argpartition(-similarity, min(k, len(similarity)) - 1)[:k]
            hits += [(int(self.overlay_ids[i]), float(similarity[i])) for i in top if similarity[i] > 0]
        return sorted(hits, key=lambda hit: (-hit[1], hit[0]))[:k]

    @classmethod
    def build(cls, folder, db, dimension, on_progress=None, cancelled=lambda: False):
        """Stream every vector from SQLite into a new base; meta.json is the commit point."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        staging = folder / "staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        try:
            # 8-bit scalar quantization under the default L2 metric. Stored vectors and
            # queries are unit length, so L2² = 2 - 2·cos and the ranking is identical
            # to inner product; search() converts back. Measured on 1.23M vectors:
            # id-recall@32 0.91 at efSearch=512 (flat: 0.90), cosine error ~0.0002,
            # 1.3 GiB instead of 4.9 GiB in RAM (the mmap flag is not honoured on
            # Windows) and on disk. Training uses a random sample of chunk ids.
            quantized = True
            index = faiss.IndexHNSWSQ(dimension, faiss.ScalarQuantizer.QT_8bit, LINKS)
            index.hnsw.efConstruction = EF_CONSTRUCTION
            if BUILD_THREADS:
                faiss.omp_set_num_threads(BUILD_THREADS)
            db.execute("BEGIN")  # one consistent snapshot for the whole build
            try:
                count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
                if quantized:
                    # Random chunk ids (from the covering index, cheap) -> their vectors.
                    sample_ids = [row[0] for row in db.execute(
                        "SELECT rowid FROM chunks INDEXED BY chunks_by_file ORDER BY random() LIMIT 65536")]
                    index.train(_fetch(db, sample_ids))
                parts, done = [], 0
                cursor = db.execute("SELECT id,vector FROM chunks ORDER BY id")
                while True:
                    if cancelled():
                        raise _Cancelled()
                    page = cursor.fetchmany(PAGE)
                    if not page:
                        break
                    index.add(np.frombuffer(b"".join(row[1] for row in page), dtype="<f4").reshape(len(page), dimension))
                    parts.append(np.fromiter((row[0] for row in page), dtype=np.int64, count=len(page)))
                    done += len(page)
                    if on_progress is not None:
                        on_progress(done, count)
            finally:
                db.execute("COMMIT")
            if index.ntotal != count:
                raise RuntimeError("构建向量索引期间文档发生变化，请重新学习。")
            # Generation-numbered targets are never mapped by a live index, so
            # replacing them is safe on Windows; meta.json is the commit point.
            generation = 0
            if (folder / "meta.json").exists():
                try:
                    generation = int(json.loads((folder / "meta.json").read_text(encoding="utf-8"))["generation"]) + 1
                except (ValueError, KeyError):
                    generation = 0
            fresh = cls(folder, dimension)
            fresh.generation = generation
            faiss.write_index(index, str(fresh.base_path))
            np.save(fresh.ids_path, np.concatenate(parts) if parts else np.empty(0, dtype=np.int64),
                    allow_pickle=False)
            (staging / "meta.json").write_text(json.dumps(
                {"format": FORMAT, "generation": generation, "dimension": dimension, "count": count,
                 "quantized": quantized}), encoding="utf-8")
            os.replace(staging / "meta.json", folder / "meta.json")   # commit point
            del index
            gc.collect()
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        loaded = cls.open(folder, dimension)
        if loaded is not None:
            loaded.sweep()
        return loaded
