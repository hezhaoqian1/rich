"""Differential & invariant checker comparing rich.cells against wcwidth."""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import wcwidth

from lab.corpus import ALL_CASES
from rich._unicode_data import load as load_rich_unicode
from rich.cells import (
    cell_len,
    chop_cells,
    get_character_cell_size,
    set_cell_size,
    split_graphemes,
    split_text,
)


def _uax_spans(text: str) -> list[tuple[int, int, str]]:
    spans, pos = [], 0
    for gr in wcwidth.iter_graphemes(text):
        spans.append((pos, pos + len(gr), gr))
        pos += len(gr)
    return spans


def _is_vs15_only(text: str) -> bool:
    if "\ufe0e" not in text:
        return False
    s = text.replace("\ufe0e", "")
    return cell_len(s) == wcwidth.wcswidth(s)


def _split_breaks_uax(
    text: str, left: str, right: str, uax: list[tuple[int, int, str]]
) -> str | None:
    bounds = {0, len(text)} | {e for _, e, _ in uax}
    if left + right == text:
        cut = len(left)
        if cut not in bounds:
            for s, e, gr in uax:
                if s < cut < e:
                    return f"split {gr!r}: {text[s:cut]!r}|{text[cut:e]!r}"
        return None
    if left.endswith(" ") and right.startswith(" "):
        a, b = len(left) - 1, len(text) - len(right) + 1
        if text.startswith(left[:-1]) and text.endswith(right[1:]) and a < b:
            if (a, b) not in {(s, e) for s, e, _ in uax}:
                return f"wide-split broke {text[a:b]!r} -> ({left!r}, {right!r})"
    return None


def sweep_codepoints() -> dict[str, Any]:
    """Sweep U+0000..U+10FFFF (excl. surrogates) against wcwidth.wcwidth."""
    t0 = time.perf_counter()
    internal: list[str] = []
    ctrl = 0
    consensus: dict[str, list[str]] = defaultdict(list)
    u18_lag: Counter[str] = Counter()
    _get, _cl, _wc = get_character_cell_size, cell_len, wcwidth.wcwidth

    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        rw, sw = _get(ch), _cl(ch)
        if rw != sw and len(internal) < 20:
            internal.append(f"U+{cp:04X}: char={rw} vs str={sw}")
        ww = _wc(ch)
        if rw == ww:
            continue
        if (0x01 <= cp <= 0x1F or 0x7F <= cp <= 0x9F) and rw == 0 and ww == -1:
            ctrl += 1
        elif 0x1F1E6 <= cp <= 0x1F1FF:
            consensus["regional_indicator (rich=1,wc=2)"].append(f"U+{cp:04X}")
        elif 0x1F3FB <= cp <= 0x1F3FF:
            consensus["skin_tone_modifier (rich=0,wc=2)"].append(f"U+{cp:04X}")
        elif unicodedata.category(ch) == "Cn":
            u18_lag[f"unicode_17_vs_18_Cn(rich={rw},wc={ww})"] += 1
        else:
            cat = unicodedata.category(ch)
            consensus[f"{cat}(rich={rw},wc={ww})"].append(f"U+{cp:04X}")

    return {
        "rich_unicode": load_rich_unicode("auto").unicode_version,
        "wcwidth": wcwidth.__version__,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "internal_bugs": internal,
        "info_control_conv": ctrl,
        "info_unicode18_lag": dict(u18_lag),
        "consensus": {k: (len(v), v[:4]) for k, v in sorted(consensus.items())},
    }


def sweep_corpus() -> dict[str, Any]:
    cases = [*ALL_CASES, ("ascii", "empty", ""), ("ascii", "short", "abc")]
    bugs: dict[str, list[str]] = defaultdict(list)

    for _cat, label, s in cases:
        rw, ww = cell_len(s), wcwidth.wcswidth(s)
        uax = _uax_spans(s)
        uax_b = {0, len(s)} | {e for _, e, _ in uax}

        if ww == -1:
            bugs["info_control_chars"].append(f"[{label}] {s!r} rich={rw}")
        elif rw != ww:
            key = "info_vs15_deferred" if _is_vs15_only(s) else "consensus_width"
            bugs[key].append(f"[{label}] {s!r} rich={rw} wc={ww}")

        spans, total = split_graphemes(s)
        ok = (not s and not spans) or (
            bool(spans)
            and spans[0][0] == 0
            and spans[-1][1] == len(s)
            and all(a < b for a, b, _ in spans)
            and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
        )
        if sum(w for _, _, w in spans) != total or total != rw or not ok:
            bugs["split_graphemes_bug"].append(f"[{label}] {s!r} cl={rw} tot={total}")
        cuts = sorted(({e for _, e, _ in spans} | {0, len(s)}) - uax_b)
        if cuts:
            bugs["grapheme_splits_uax29"].append(f"[{label}] {s!r} cuts={cuts}")

        seen: set[str] = set()
        for pos in range(-1, rw + 3):
            try:
                left, right = split_text(s, pos)
            except Exception as exc:
                bugs["split_text_crash"].append(f"[{label}] pos={pos} {exc!r}")
                break
            exp_l = min(max(pos, 0), rw)
            lw, rrw = cell_len(left), cell_len(right)
            if "sw" not in seen and (lw != exp_l or lw + rrw != rw):
                seen.add("sw")
                bugs["split_text_width_bug"].append(
                    f"[{label}] p={pos} {left!r}|{right!r}"
                )
            if pos >= 0 and "sg" not in seen:
                err = _split_breaks_uax(s, left, right, uax)
                if err:
                    seen.add("sg")
                    bugs["split_text_grapheme_bug"].append(f"[{label}] p={pos} {err}")

        for w in range(-1, rw + 4):
            try:
                out = set_cell_size(s, w)
            except Exception as exc:
                bugs["set_cell_size_crash"].append(f"[{label}] w={w} {exc!r}")
                break
            if "cw" not in seen and cell_len(out) != max(w, 0):
                seen.add("cw")
                bugs["set_cell_size_width_bug"].append(f"[{label}] w={w} -> {out!r}")
            st = out.rstrip(" ")
            if w >= 0 and "cg" not in seen and st and s.startswith(st):
                if len(st) not in uax_b:
                    seen.add("cg")
                    bugs["set_cell_size_grapheme_bug"].append(
                        f"[{label}] w={w}->{out!r}"
                    )

        for w in (1, 2, 3, 5, 10):
            try:
                lines = chop_cells(s, w)
            except Exception as exc:
                bugs["chop_cells_crash"].append(f"[{label}] w={w} {exc!r}")
                break
            if f"hw{w}" not in seen and any(cell_len(ln) > w for ln in lines):
                seen.add(f"hw{w}")
                bugs["chop_cells_width_bug"].append(f"[{label}] w={w} {lines[:4]!r}")
            struct_bad = (
                (lines != []) if rw == 0 else ("".join(lines) != s or "" in lines)
            )
            if "hs" not in seen and struct_bad:
                seen.add("hs")
                bugs["chop_cells_struct_bug"].append(f"[{label}] w={w} {lines[:4]!r}")
            if "hg" not in seen and "".join(lines) == s:
                off = 0
                for ln in lines[:-1]:
                    off += len(ln)
                    if off not in uax_b:
                        seen.add("hg")
                        bugs["chop_cells_grapheme_bug"].append(
                            f"[{label}] w={w} {lines[:4]!r}"
                        )
                        break

    return {"cases": len(cases), **{k: v for k, v in sorted(bugs.items())}}


def main() -> None:
    p = argparse.ArgumentParser(description="rich.cells vs wcwidth checker")
    p.add_argument("--skip-codepoints", action="store_true")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()

    cp = None if args.skip_codepoints else sweep_codepoints()
    corp = sweep_corpus()
    u_ver = load_rich_unicode("auto").unicode_version
    print(f"=== rich.cells vs wcwidth ({u_ver} vs {wcwidth.__version__}) ===")
    if cp:
        print(
            f"[Codepoints {cp['elapsed_ms']}ms] internal={len(cp['internal_bugs'])} ctrl={cp['info_control_conv']}"
        )
        print(
            f"  info_u18_lag={cp['info_unicode18_lag']} | consensus={cp['consensus']}"
        )
    print(f"[Corpus cases={corp['cases']}]")
    for k, items in corp.items():
        if k == "cases":
            continue
        tag = "INFO" if k.startswith("info_") else "BUG "
        print(f"  {tag} {k:28} count={len(items)}")
        for line in items[:4]:
            print(f"       {line}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"codepoints": cp, "corpus": corp}, indent=2, ensure_ascii=False
        )
        args.json.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
