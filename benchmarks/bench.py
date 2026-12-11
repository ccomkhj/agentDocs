"""Reproducible micro-benchmark: ingest a synthetic drive, then time the query paths.

    python benchmarks/bench.py --files 10000

Uses the dependency-free `hash` embedder so the numbers measure agentDocs itself
(indexing, BM25, vector scan, trigram-filtered grep), not an embedding model.
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import tempfile
import time

from agentdocs.config import Settings
from agentdocs.service import Engine

TOPICS = [
    "deploy",
    "server",
    "latency",
    "cache",
    "queue",
    "retry",
    "timeout",
    "database",
    "index",
    "shard",
    "replica",
    "payment",
    "invoice",
    "refund",
    "customer",
    "contract",
    "policy",
    "budget",
    "forecast",
    "roadmap",
    "incident",
    "rollback",
    "migration",
    "schema",
    "backup",
    "restore",
    "login",
    "password",
    "token",
    "session",
    "audit",
    "compliance",
    "vendor",
    "onboarding",
    "payroll",
    "benefits",
    "travel",
    "expense",
    "hiring",
    "interview",
    "review",
    "release",
    "feature",
    "experiment",
    "metric",
    "dashboard",
    "alert",
]
SYLLABLES = [c + v for c in "bdklmnrstv" for v in "aeiou"]


def make_vocabulary(rng: random.Random, size: int = 30_000) -> tuple[list[str], list[float]]:
    """Pseudo-words with Zipfian frequencies, like natural language."""
    words = list(TOPICS)
    seen = set(words)
    while len(words) < size:
        w = "".join(rng.choices(SYLLABLES, k=rng.randint(2, 4)))
        if w not in seen:
            seen.add(w)
            words.append(w)
    rng.shuffle(words)
    return words, list(itertools.accumulate(1.0 / (rank + 1) for rank in range(size)))


def make_doc(rng: random.Random, i: int, words: list[str], weights: list[float]) -> str:
    def text(k: int) -> str:
        return " ".join(rng.choices(words, cum_weights=weights, k=k))

    out = [f"# Document {i}: {text(4)}", ""]
    for s in range(rng.randint(3, 7)):
        out += [f"## Section {s + 1} {text(2)}", ""]
        for _ in range(rng.randint(2, 5)):
            out += [text(rng.randint(40, 90)) + ".", ""]
    if i % 500 == 0:  # rare needles for grep
        out.append(f"TODO(owner{i}): rotate credential KEY-{i:06d} before the audit")
    return "\n".join(out)


def timed(fn, repeat: int = 20) -> tuple[float, float]:
    samples = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t) * 1000)
    samples.sort()
    return statistics.median(samples), samples[int(len(samples) * 0.95) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=10_000)
    args = ap.parse_args()
    rng = random.Random(42)
    words, weights = make_vocabulary(rng)

    with tempfile.TemporaryDirectory() as tmp:
        engine = Engine(Settings(data_dir=tmp, embeddings="hash"))
        drive = engine.drive()
        total = 0
        t0 = time.perf_counter()
        for i in range(args.files):
            doc = make_doc(rng, i, words, weights)
            total += len(doc)
            drive.write(f"/corpus/{i % 100:02d}/doc-{i:06d}.md", doc)
        ingest = time.perf_counter() - t0
        stats = drive.stats()
        print(f"corpus: {stats['files']:,} files, {total / 1e6:.1f} MB of text, "
              f"{stats['chunks']:,} chunks")  # fmt: skip
        print(f"ingest: {ingest:.1f}s ({args.files / ingest:,.0f} files/s, single thread)\n")

        queries = ["refund policy for customer contract", "database replica latency",
                   "how do we retry a failed deploy", "budget forecast roadmap"]  # fmt: skip
        it = iter(range(10**9))
        rows = [
            ("search (hybrid)", lambda: drive.search(queries[next(it) % 4])),
            ("search (keyword)", lambda: drive.search(queries[next(it) % 4], mode="keyword")),
            ("search (semantic)", lambda: drive.search(queries[next(it) % 4], mode="semantic")),
            ("search (hybrid, scoped to a directory)",
             lambda: drive.search(queries[next(it) % 4], path="/corpus/07")),
            ("grep literal, trigram index  KEY-005000", lambda: drive.grep("KEY-005000")),
            ("grep regex, trigram index    TODO\\(owner\\d+\\): rotate",
             lambda: drive.grep(r"TODO\(owner\d+\): rotate")),
            ("grep regex, no literal: full scan   K.Y-\\d{6}",
             lambda: drive.grep(r"K.Y-\d{6}")),
            ("read 200 lines", lambda: drive.read("/corpus/07/doc-000007.md", 1, 200)),
            ("ls /corpus", lambda: drive.ls("/corpus")),
            ("glob **/doc-0050*.md", lambda: drive.glob("**/doc-0050*.md")),
        ]  # fmt: skip
        print(f"{'operation':<52}{'p50':>10}{'p95':>10}")
        for name, fn in rows:
            p50, p95 = timed(fn, repeat=5 if "full scan" in name else 20)
            print(f"{name:<52}{p50:>8.1f}ms{p95:>8.1f}ms")
        engine.close()


if __name__ == "__main__":
    main()
