"""Reproducible benchmark CLI for Rich with SHA-256 output integrity verification."""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from lab.corpus import ALL_STRINGS, MIXED_SENTENCES, TABLE_CELL_SAMPLES
from rich.cells import cached_cell_len, cell_len
from rich.console import Console
from rich.table import Table
from rich.text import Text


def _console(width: int = 120) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    kw = dict(
        height=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    return Console(file=buf, width=width, **kw), buf


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    r = 0.95 * (len(s) - 1)
    lo, hi = math.floor(r), math.ceil(r)
    return s[lo] + (r - lo) * (s[hi] - s[lo])


def bench_table_10k_ascii() -> str:
    con, buf = _console(120)
    tbl = Table(title="Benchmark ASCII Table (10k rows)")
    for col, sty, rj in (
        ("ID", "cyan", True),
        ("Service", "magenta", False),
        ("Region", "green", False),
        ("Latency", "yellow", True),
        ("Message", None, False),
    ):
        tbl.add_column(
            col, justify="right" if rj else "left", style=sty, no_wrap=(col == "ID")
        )
    svcs = ("auth-api", "billing", "edge-proxy", "indexer", "metrics-db")
    regs = ("us-east-1", "eu-west-1", "ap-northeast-1", "us-west-2")
    for i in range(10_000):
        lat = f"{(i * 17) % 997}.{(i * 7) % 10}ms"
        msg = f"request={i:06d} status=200 ok bytes={1024 + (i % 4096)}"
        tbl.add_row(str(i), svcs[i % 5], regs[i % 4], lat, msg)
    con.print(tbl)
    return buf.getvalue()


def bench_table_2k_cjk_emoji() -> str:
    con, buf = _console(100)
    tbl = Table(title="混合宽字符表格基准测试 🚀 (2k rows)")
    tbl.add_column("编号", justify="right", style="cyan", no_wrap=True)
    tbl.add_column("状态", justify="center", style="green")
    tbl.add_column("内容", style="white", overflow="fold")
    tbl.add_column("备注", justify="right", style="magenta", overflow="ellipsis")
    nc, ns = len(TABLE_CELL_SAMPLES), len(MIXED_SENTENCES)
    for i in range(2_000):
        c1, s1 = TABLE_CELL_SAMPLES[i % nc], MIXED_SENTENCES[i % ns]
        tbl.add_row(f"#{i:04d}", c1, s1, TABLE_CELL_SAMPLES[(i * 3 + 1) % nc])
    con.print(tbl)
    return buf.getvalue()


def bench_log_5k_markup() -> str:
    con, buf = _console(120)
    lvls = (
        "[bold green]INFO [/]",
        "[bold yellow]WARN [/]",
        "[bold red]ERROR[/]",
        "[dim cyan]DEBUG[/]",
    )
    tmpls = (
        "{l} [dim]16:00:{s:02d}[/] [bold]w-{w}[/]: jobs=[cyan]{n}[/] ms=[magenta]{m}[/]",
        "{l} [dim]16:00:{s:02d}[/] [bold]c-{w}[/]: hit=[green]98.{r}%[/] (東京 🚀) k={n}",
        "{l} [dim]16:00:{s:02d}[/] [bold]db-{w}[/]: [italic]SELECT * FROM e WHERE id={n}[/]",
    )
    for i in range(5_000):
        line = tmpls[i % 3].format(
            l=lvls[i % 4], s=i % 60, w=i % 16, n=i, m=(i * 13) % 500, r=i % 100
        )
        con.print(line)
    return buf.getvalue()


_LONG_CJK = (
    "现代终端排版系统需要精确处理简体中文、繁體中文、日本語、한국어与表情 🚀🔥❤️‍🔥👨‍👩‍👧‍👦。\n\n"
    "窄屏自动换行必须保持字素簇完整，避免将 🇨🇳🇺🇸🇯🇵 或 👍🏽 拆成碎片，并对齐 cafe\u0301、เป็นเกม、ＡＢＣ。\n\n"
) * 60
_LONG_ASCII = (
    "Rich is a Python library for rich text and terminal formatting supporting tables, "
    "panels, progress bars, syntax highlighting, and flexible line wrapping.\n\n"
    "Reproducible benchmarks hash output bytes with SHA-256 so every optimization "
    "proves byte-for-byte rendering equivalence.\n\n"
) * 90
_CELL_SAMPLES = (
    [f"ascii-fast-path-line-{i:04d}-status=200" for i in range(2_000)]
    + [f"{ALL_STRINGS[i % len(ALL_STRINGS)]} #{i}" for i in range(4_000)]
    + [MIXED_SENTENCES[i % len(MIXED_SENTENCES)] for i in range(4_000)]
    + ["中文テスト🚀cafe\u0301❤️‍🔥🇨🇳 " * 40] * 200
    + ["the quick brown fox jumps over the lazy dog 0123456789 " * 15] * 200
)


def _wrap_doc(doc: str) -> str:
    con, _ = _console(80)
    out = [
        "\n".join(ln.plain for ln in Text(doc).wrap(con, w, overflow="fold"))
        for w in (20, 40, 60)
    ]
    return "\n---\n".join(out)


def bench_cell_len_mixed() -> str:
    cached_cell_len.cache_clear()
    _cl = cell_len
    return ",".join(str(_cl(s)) for s in _CELL_SAMPLES)


BENCHMARKS: list[tuple[str, Callable[[], str], int]] = [
    ("table_10k_ascii", bench_table_10k_ascii, 3),
    ("table_2k_cjk_emoji", bench_table_2k_cjk_emoji, 5),
    ("log_5k_markup", bench_log_5k_markup, 5),
    ("wrap_long_cjk", lambda: _wrap_doc(_LONG_CJK), 5),
    ("wrap_long_ascii", lambda: _wrap_doc(_LONG_ASCII), 5),
    ("cell_len_mixed", bench_cell_len_mixed, 5),
]


def run_one(
    name: str, fn: Callable[[], str], rounds: int, warmup: int
) -> dict[str, Any]:
    exp_hash, exp_bytes = None, 0
    for _ in range(warmup):
        b = fn().encode("utf-8")
        exp_bytes, exp_hash = len(b), hashlib.sha256(b).hexdigest()

    times: list[float] = []
    for r in range(rounds):
        gc.collect()
        t0 = time.perf_counter()
        out = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        b = out.encode("utf-8")
        h = hashlib.sha256(b).hexdigest()
        if exp_hash is None:
            exp_bytes, exp_hash = len(b), h
        elif h != exp_hash:
            raise AssertionError(f"Non-deterministic {name!r} r={r}: {h} != {exp_hash}")
        times.append(dt)

    return {
        "name": name,
        "rounds": rounds,
        "median_ms": round(statistics.median(times), 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "p95_ms": round(_p95(times), 2),
        "output_bytes": exp_bytes,
        "sha256": exp_hash,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Reproducible Rich benchmarks with SHA-256")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--only", type=str, default=None)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--compare", type=Path, default=None)
    args = p.parse_args()

    sel = {n.strip() for n in args.only.split(",") if n.strip()} if args.only else None
    base_map: dict[str, dict[str, Any]] = {}
    if args.compare:
        raw = json.loads(args.compare.read_text("utf-8"))
        base_map = {r["name"]: r for r in raw.get("results", [])}

    hdr = f"{'Benchmark':20} {'Rnds':>4} {'Median':>9} {'Min':>8} {'Max':>8} {'p95':>8} {'Bytes':>10} {'SHA-256 (16)'}"
    print(hdr)
    print("-" * len(hdr))
    results, mismatch = [], False
    for name, fn, def_r in BENCHMARKS:
        if sel and name not in sel:
            continue
        quick_r = 1 if name == "table_10k_ascii" else 2
        rnds = args.rounds or (quick_r if args.quick else def_r)
        r = run_one(name, fn, rounds=rnds, warmup=0 if args.quick else 1)
        results.append(r)
        tag = ""
        if name in base_map:
            b = base_map[name]
            same = b["sha256"] == r["sha256"]
            mismatch |= not same
            ratio = b["median_ms"] / max(r["median_ms"], 1e-6)
            tag = f"  [{ratio:.2f}x|{'OK' if same else 'MISMATCH!'}]"
        print(
            f"{r['name']:20} {r['rounds']:4d} {r['median_ms']:9.2f} {r['min_ms']:8.2f} "
            f"{r['max_ms']:8.2f} {r['p95_ms']:8.2f} {r['output_bytes']:10,d} {r['sha256'][:16]}{tag}"
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"python": sys.version, "results": results}, indent=2)
        args.json.write_text(payload, "utf-8")
    if mismatch:
        sys.exit("ERROR: SHA-256 hash mismatch against baseline!")


if __name__ == "__main__":
    main()
