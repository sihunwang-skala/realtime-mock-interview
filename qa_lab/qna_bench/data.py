"""Benchmark INPUTS only: RFP pages, slides, one speech transcript. This module (and every generator) never reads the answer key."""
from __future__ import annotations
import json, pathlib, re, subprocess
from dataclasses import dataclass

@dataclass
class Chunk:
    id: str      # "RFP p.4" | "PPT 7"
    text: str

class Dataset:
    """A dataset folder holds dataset.json: {"rfp": path, "proposal": path|null, "slides": path, "transcripts": [paths]} (relative paths)."""
    def __init__(self, root: str | pathlib.Path):
        self.root = pathlib.Path(root); spec = json.loads((self.root / "dataset.json").read_text())
        self.rfp = self._pages(self.root / spec["rfp"], "RFP")
        self.slides = self._slides(self.root / spec["slides"])
        self.proposal = self._pages(self.root / spec["proposal"], "제안서") if spec.get("proposal") else []
        self.transcripts = {pathlib.Path(p).stem: (self.root / p).read_text().strip() for p in spec["transcripts"]}
    @staticmethod
    def _pages(path: pathlib.Path, label: str) -> list[Chunk]:
        if path.suffix.lower() != ".pdf": return [Chunk(f"{label} p.1", path.read_text())]
        n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout).group(1))
        out = []
        for i in range(1, n + 1):
            t = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", str(path), "-"], capture_output=True, text=True).stdout
            t = "\n".join(re.sub(r" {2,}", "  ", l).strip() for l in t.split("\n") if l.strip())
            if t: out.append(Chunk(f"{label} p.{i}", t))
        return out
    @staticmethod
    def _slides(path: pathlib.Path) -> list[Chunk]:
        from ..core.extract import extract
        text = extract(path.name, path.read_bytes()).text
        parts = re.split(r"(?m)^\[슬라이드 (\d+)\]\s*$", text)
        return [Chunk(f"PPT {parts[i]}", parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]
    def materials_text(self, transcript: str, name: str) -> str:
        """The labelled passage the live product builds from uploaded files."""
        blocks = ["[RFP: rfp.pdf]\n" + "\n".join(c.text for c in self.rfp)]
        if self.proposal: blocks.append("[제안서: proposal]\n" + "\n".join(c.text for c in self.proposal))
        blocks.append("[발표자료: slides.pptx]\n" + "\n\n".join(c.text for c in self.slides))
        blocks.append(f"[발표 전사: {name}]\n" + transcript)
        return "\n\n".join(blocks)

def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if len(s.strip()) > 3]

def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
