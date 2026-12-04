"""Read the RFP's score table from text that keeps column positions ("pdftotext -layout") or from "a | b | c" rows.
Two common shapes are read:
  A  one row per criterion:            품질 관리        40      검수 절차와 기준
  B  two score columns (서류, 발표) with merged cells: group names in the left margin, one "30   10" pair per group, a "합계" row
Shape B is accepted ONLY when the number of group names equals the number of score pairs and both columns add up to the 합계 row.
Nothing is guessed: an unreadable table gives an empty list."""
from __future__ import annotations
import re

_HEAD = re.compile(r"평가\s*(항목|지표|기준|부문)")
_ROW = re.compile(r"^\s*(?P<name>[가-힣A-Za-z][^|\d·※□■]{1,28}?)(?:\s{2,}|\s*\|\s*)(?P<pts>\d{1,3})\s*점?(?:(?:\s{2,}|\s*\|\s*)(?P<desc>\D.*))?\s*$")
_PAIR = re.compile(r"(?:^|\s)(\d{1,3})\s+(\d{1,3})\s*$")
_TOTAL = re.compile(r"(합\s*계|총\s*점|총\s*계)")

def _shape_a(lines: list[str]) -> list[tuple[str, int, str]]:
    rows, started, misses = [], False, 0
    for line in lines:
        m = _ROW.match(line)
        if m and 0 < int(m["pts"]) <= 100 and not _TOTAL.search(m["name"]):
            rows.append((re.sub(r"\s+", " ", m["name"]).strip(), int(m["pts"]), (m["desc"] or "").strip())); started = True; misses = 0
        elif started:
            misses += 1
            if _TOTAL.search(line) or re.match(r"\s*\d+\.\s", line) or misses > 3: break
    return rows if len(rows) >= 2 else []

def _shape_b(header: str, lines: list[str]) -> list[tuple[str, int, str]]:
    col = 1 if header.index("서류") < header.index("발표") else 0          # the PRESENTATION column: these questions come after a presentation
    pairs, labels, total = [], [], None
    for i, line in enumerate(lines):
        hit = _PAIR.search(line)
        if _TOTAL.search(line):
            total = (int(hit[1]), int(hit[2])) if hit else None; break
        if hit: pairs.append((i, (int(hit[1]), int(hit[2]))))
        m = re.match(r"^ {0,3}([가-힣][가-힣·A-Za-z ]*?)(?=\s{2,}|\s*$)", line)       # left margin = the group (merged cell) column
        if m and not _HEAD.search(m[1]): labels.append((i, m[1].strip()))
    if not pairs or total is None: return []
    def cluster(gap: int) -> list[list]:
        groups: list[list] = []
        for i, w in labels:
            if groups and i - groups[-1][0] <= gap: groups[-1][0] = i; groups[-1][1].append(w)
            else: groups.append([i, [w]])
        return groups
    groups = next((g for g in (cluster(2), cluster(1)) if len(g) == len(pairs)), [])        # a wrapped group name sits on neighbouring lines
    if len(groups) != len(pairs) or any(sum(p[1][c] for p in pairs) != total[c] for c in (0, 1)): return []
    return [(" ".join(g[1]), p[1][col], "") for g, p in zip(groups, pairs) if p[1][col] > 0]

def score_table(text: str) -> list[tuple[str, int, str]]:
    lines = (text or "").split("\n")
    for i, line in enumerate(lines):
        if "배점" not in line: continue
        window = lines[max(0, i - 3): i + 90]
        near = "\n".join(lines[max(0, i - 3): i + 5])
        if not _HEAD.search(near): continue
        header = next((l for l in lines[i: i + 5] if "서류" in l and "발표" in l), None)
        rows = _shape_b(header, lines[lines.index(header, i) + 1: i + 90]) if header else _shape_a(lines[i + 1: i + 60])
        if rows: return rows
    return []
