"""Deterministic layout width & grapheme invariant checker for Rich renderables."""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import wcwidth

from lab.corpus import CORPUS
from rich import box
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

WIDTHS = [1, 2, 3, 4, 5, 8, 10, 15, 20, 31, 40, 80]
_BOX_LEFT = set("╭╰│┌└┏┗┃┡├")
_PICKS = {
    "cjk_ideographs": (0, 5, 6),
    "cjk_width_forms": (1, 4),
    "combining_scripts": (0, 6, 9, 11),
    "zero_width_format": (1,),
    "emoji_vs": (3, 7),
    "emoji_skin_tones": (0, 1),
    "emoji_zwj": (0, 1, 4, 6, 7),
    "flags_keycaps_tags": (0, 3, 5, 8),
    "mixed_realistic": (0,),
}
STRUCTURED = [CORPUS[c][i] for c, idxs in _PICKS.items() for i in idxs]
_TOKENS = (
    "abc 中文 日本語 한글 ＡＢ ｶﾞ e\u0301 ที่ कि \u1100\u1161\u11a8 \u200b 😀 "
    "\u2764\ufe0f \u2614\ufe0e \U0001f3fd 👍\U0001f3fd 👩\u200d🔧 "
    "\u2764\ufe0f\u200d🔥 👨\u200d👩\u200d👧\u200d👦 🇨🇳 🇨 1\ufe0f\u20e3"
).split(" ") + [" "]


def _console(w: int) -> Console:
    # height + _environ={} prevent TERM=dumb from overriding width to 80
    kw = dict(
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    return Console(file=io.StringIO(), width=w, **kw)


def _vs15_only(line: str) -> bool:
    if "\ufe0e" not in line:
        return False
    s = line.replace("\ufe0e", "")
    return cell_len(s) == wcwidth.wcswidth(s)


class Tracker:
    def __init__(self) -> None:
        self.checks: Counter[str] = Counter()
        self.counts: Counter[tuple[str, str]] = Counter()
        self.repros: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
        self._seen: dict[tuple[str, str], set[str]] = defaultdict(set)

    def add(self, comp: str, inv: str, sig: str, score: int, msg: str) -> None:
        key = (comp, inv)
        self.counts[key] += 1
        if sig in self._seen[key]:
            return
        self._seen[key].add(sig)
        bucket = self.repros[key]
        bucket.append((score, msg))
        bucket.sort()
        if len(bucket) > 3:
            bucket.pop()

    def check(
        self,
        comp: str,
        lines: list[str],
        w: int,
        case: str,
        exact: bool = False,
        rect: bool = False,
    ) -> None:
        rw = [cell_len(ln) for ln in lines]
        ww = [wcwidth.wcswidth(ln) for ln in lines]
        sc = len(case) + w
        for ln, r in zip(lines, rw):
            if (r != w) if exact else (r > w):
                msg = f"{case} w={w} cell_len={r} line={ln!r} out={lines[:3]!r}"
                self.add(comp, "rich_width", f"{case}:{exact}:{r-w}", sc, msg)
                break
        for ln, wc, r in zip(lines, ww, rw):
            if wc >= 0 and ((wc != w) if exact else (wc > w)):
                inv = "info_wcwidth_vs15" if _vs15_only(ln) else "wcwidth_width"
                msg = f"{case} w={w} wc={wc}(rich={r}) line={ln!r} out={lines[:3]!r}"
                self.add(comp, inv, f"{case}:{exact}:{wc-r}", sc, msg)
                break
        if rect and len(lines) >= 2:
            idx = [i for i, ln in enumerate(lines) if ln and ln[0] in _BOX_LEFT]
            if len(idx) >= 2:
                rs = {rw[i] for i in idx}
                if len(rs) > 1:
                    msg = f"{case} w={w} rich={sorted(rs)} out={lines[:4]!r}"
                    self.add(comp, "rich_rect", f"{case}:rr", sc, msg)
                ws = {ww[i] for i in idx if ww[i] >= 0}
                if len(ws) > 1:
                    v15 = any(_vs15_only(lines[i]) for i in idx) and all(
                        _vs15_only(lines[i]) or rw[i] == ww[i] for i in idx
                    )
                    inv = "info_wcwidth_vs15_rect" if v15 else "wcwidth_rect"
                    msg = f"{case} w={w} wc={sorted(ws)} out={lines[:4]!r}"
                    self.add(comp, inv, f"{case}:{inv}", sc, msg)

    def render(
        self,
        comp: str,
        case: str,
        w: int,
        obj: Any,
        exact: bool = False,
        rect: bool = False,
    ) -> None:
        self.checks[comp] += 1
        try:
            con = _console(w)
            con.print(obj)
            lines = con.export_text(styles=False).splitlines()
        except Exception as exc:
            sig = f"{case}:{type(exc).__name__}"
            self.add(comp, "crash", sig, len(case) + w, f"{case} w={w} {exc!r}")
            return
        self.check(comp, lines, w, case, exact=exact, rect=rect)


def _check_segment_split(tr: Tracker, inputs: list[tuple[str, str]]) -> None:
    comp = "Segment.split_cells"
    for label, s in inputs:
        seg, sw = Segment(s), Segment(s).cell_length
        uax, pos = [], 0
        for gr in wcwidth.iter_graphemes(s):
            uax.append((pos, pos + len(gr)))
            pos += len(gr)
        bounds, uax_set = {0, len(s)} | {e for _, e in uax}, set(uax)
        for cut in range(0, sw + 3):
            tr.checks[comp] += 1
            try:
                left, right = seg.split_cells(cut)
            except Exception as exc:
                tr.add(comp, "crash", label, len(s), f"{label} {exc!r}")
                break
            lw, rw, sc = left.cell_length, right.cell_length, len(s) + cut
            if lw != min(cut, sw) or lw + rw != sw:
                msg = f"{label} cut={cut} ({left.text!r}[{lw}],{right.text!r}[{rw}]) orig={sw}"
                tr.add(comp, "rich_width", f"{label}:w", sc, msg)
            lt, rt = left.text, right.text
            if lt + rt == s:
                broken = len(lt) not in bounds
            else:
                broken = (
                    lt.endswith(" ")
                    and rt.startswith(" ")
                    and s.startswith(lt[:-1])
                    and s.endswith(rt[1:])
                    and (len(lt) - 1, len(s) - len(rt) + 1) not in uax_set
                )
            if broken:
                msg = f"{label} cut={cut} {s!r} -> ({lt!r}, {rt!r})"
                tr.add(comp, "grapheme_split", f"{label}:g", sc, msg)


def run_all(seed: int = 20261127, random_count: int = 12) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    rands = [
        (f"rand_{i}", "".join(rng.choices(_TOKENS, k=rng.randint(2, 5))))
        for i in range(random_count)
    ]
    inputs = STRUCTURED + rands
    tr = Tracker()

    for i, (label, s) in enumerate(inputs):
        ov, ju = ("crop", "fold", "ellipsis")[i % 3], ("left", "center", "right")[i % 3]
        bx, other = (box.SQUARE, box.ROUNDED, None)[i % 3], inputs[
            (i + 7) % len(inputs)
        ][1]
        for w in WIDTHS:
            pad = (0, 1) if w >= 5 else (0, 0)
            for exp in (True, False):
                sub = Text("🔥") if exp else None
                pnl = Panel(
                    Text(s), title=Text(s[:12]), subtitle=sub, expand=exp, padding=pad
                )
                tr.render("Panel", label, w, pnl, exp, not exp)
                tbl = Table(title=Text(s[:10]), box=bx, expand=exp, padding=pad)
                tbl.add_column(Text(s[:8]), justify=ju, overflow=ov)
                tbl.add_row(Text(s))
                tr.render("Table", label, w, tbl, exp, not exp and bx is not None)
            tr.render("Rule", label, w, Rule(Text(s), align=ju), True)
            tr.render("Padding", label, w, Padding(Text(s), (0, 1), expand=True), True)
            tr.render("Padding", label, w, Padding(Text(s), (1, 2), expand=False))

            con = _console(w)
            for o in ("fold", "crop", "ellipsis"):
                for j in ("left", "center", "right", "full"):
                    tr.checks["Text.wrap"] += 1
                    lns = [x.plain for x in Text(s).wrap(con, w, justify=j, overflow=o)]
                    tr.check("Text.wrap", lns, w, f"{label}[{o},{j}]")
                for pf in (True, False):
                    tr.checks["Text.truncate"] += 1
                    t = Text(s)
                    t.truncate(w, overflow=o, pad=pf)
                    c_lbl = f"{label}[{o},pad={pf}]"
                    tr.check("Text.truncate", [t.plain], w, c_lbl, pf)

            ac = "Segment.adjust_line_length"
            s1, s2 = [Segment(s)], [Segment(s), Segment(" "), Segment(other)]
            for pf in (True, False):
                for m, segs in (("1", s1), ("2", s2)):
                    tr.checks[ac] += 1
                    out = "".join(
                        x.text for x in Segment.adjust_line_length(segs, w, pad=pf)
                    )
                    tr.check(ac, [out], w, f"{label}:{m}[pad={pf}]", pf)

    for i in range(0, len(inputs), 2):
        ch = inputs[i : i + 3]
        col = Columns([Text(v) for _, v in ch], expand=(i % 4 == 0), padding=(0, 1))
        lbl = "+".join(k for k, _ in ch)
        for w in WIDTHS:
            tr.render("Columns", lbl, w, col)

    for ti in range(12):
        nc, exp = (2 if ti % 2 == 0 else 3), bool(ti % 3 != 0)
        hdrs = [rng.choice(inputs)[1] for _ in range(nc)]
        rows = [[rng.choice(inputs)[1] for _ in range(nc)] for _ in range(2)]
        pad, ov = ((0, 1) if ti % 2 == 0 else (0, 0)), ("crop", "fold", "ellipsis")[
            ti % 3
        ]
        for w in WIDTHS:
            tbl = Table(
                title=Text(hdrs[0][:10]), box=box.SQUARE, expand=exp, padding=pad
            )
            for h in hdrs:
                tbl.add_column(Text(h[:8]), overflow=ov)
            for r in rows:
                tbl.add_row(*[Text(x) for x in r])
            tr.render("Table", f"multi_{nc}c_t{ti}", w, tbl, exp, not exp)

    _check_segment_split(tr, inputs)
    vios = {f"{c}:{i}": n for (c, i), n in sorted(tr.counts.items())}
    reps = {f"{c}:{i}": [m for _, m in rs] for (c, i), rs in sorted(tr.repros.items())}
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "seed": seed,
        "elapsed_ms": ms,
        "checks": dict(tr.checks),
        "violations": vios,
        "repros": reps,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Rich layout invariant checker")
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--random-count", type=int, default=12)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()

    rep = run_all(seed=args.seed, random_count=args.random_count)
    tot = sum(rep["checks"].values())
    hdr = (
        f"Layout Invariants (seed={rep['seed']}, checks={tot:,}, {rep['elapsed_ms']}ms)"
    )
    print(f"=== {hdr} ===")
    for k, n in rep["violations"].items():
        tag = "INFO" if ":info_" in k else "BUG "
        print(f"  {tag} {k:44} count={n}")
        for ex in rep["repros"][k][:2]:
            print(f"       {ex}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(rep, indent=2, ensure_ascii=False)
        args.json.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
