"""Scoring. The ONLY module that reads the answer key. A finding counts for a ground-truth item when it is about the same spoken
statement AND its question is about the same point (same numbers or key terms); identical wording is not required.
  python -m qa_lab.qna_bench.evaluate --dataset data/qna_benchmark --run runs/baseline/rag_batch_qwen2.5-7b"""
from __future__ import annotations
import argparse, json, pathlib, re, statistics as st
from .common import overlap
from ..core.interjection import _kw

ERROR_TYPES = {"violation", "mismatch", "arithmetic", "contradiction"}

def nums(t): return {x.replace(",", "") for x in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", t or "") }

def load_truth(root: pathlib.Path):
    g = json.loads((root / "package/ground_truth/ground_truth.json").read_text()); shared = g["shared_findings"]; cases = {}
    extra = root / "discarded.json"; withdrawn = json.loads(extra.read_text()) if extra.exists() else {}      # answer data: stays beside the dataset, never in the code
    for c in g["cases"]:
        for x in c["injected"]:
            if x["id"] in withdrawn: x["discarded"] = withdrawn[x["id"]]
    for c in g["cases"]:
        cases[c["file"].replace(".txt", "")] = {"targets": [x for x in c["injected"] if x.get("should_flag", True)], "controls": [x for x in c["injected"] if not x.get("should_flag", True)],
                                               "shared": [s for s in shared if s["id"] in c["shared_ids"]]}
    return cases

def pages(source: str) -> set[str]:
    out = set()
    for label, spec in re.findall(r"(PPT|RFP PDF)\s*([\d~, ]+)", source):
        for part in spec.split(","):
            r = [int(x) for x in re.findall(r"\d+", part)]
            if not r: continue
            for i in range(r[0], r[-1] + 1): out.add(("PPT " if label == "PPT" else "RFP p.") + str(i))
    return out

def cited(source: str) -> set[str]:
    """Pages named in a finding's source field ("RFP p.14, PPT 7" -> two pages)."""
    return {("PPT " if lab.startswith("PPT") else "RFP p.") + n for lab, n in re.findall(r"(PPT|RFP\s*(?:PDF\s*)?p\.)\s*(\d+)", source or "")}

def same_point(f: dict, item: dict, strong: bool) -> bool:
    ref = " ".join(str(item.get(k, "")) for k in ("quote", "question", "expected")); body = f["question"] + " " + f.get("evidence", "")
    n = len(nums(f["question"]) & nums(ref)); k = len(_kw(f["question"]) & _kw(ref))
    return (n >= 1 and k >= 2) or k >= 4 if strong else (n >= 1 and k >= 1) or k >= 2 or len(_kw(body) & _kw(ref)) >= 4

def match(f: dict, item: dict) -> bool:
    u = f.get("utterance", "")
    if u and len(u) <= 300: return overlap(u, item["quote"]) >= 0.6 and same_point(f, item, False)
    if u: return overlap(u, item["quote"]) >= 0.8 and same_point(f, item, True)            # anchored only to a paragraph: needs stronger agreement
    return bool(nums(f["question"]) & nums(item["quote"])) and same_point(f, item, True)   # not tied to a sentence (e.g. rule planner)

def control_flagged(f: dict, item: dict) -> bool:
    if not f.get("utterance") or len(f["utterance"]) > 300 or overlap(f["utterance"], item["quote"]) < 0.6: return False
    return f["type"] in ERROR_TYPES or bool(re.search(item.get("discarded") or r"(?!x)x", f["question"]))      # "discarded": a value the speaker explicitly withdrew

def evaluate(root: pathlib.Path, run: pathlib.Path) -> dict:
    truth = load_truth(root); rows = []; items = []
    for p in sorted(run.glob("presentation_*.json")):
        r = json.loads(p.read_text()); t = truth[r["session"]]; qs = r["questions"]; cands = r["candidates"]
        def ranks(it): return [i for i, f in enumerate(qs) if match(f, it)]
        matched_q: dict[int, str] = {}
        for kind, group in (("injected", t["targets"]), ("shared", t["shared"])):
            for it in group:
                rk = ranks(it); cand = any(match(f, it) for f in cands)
                for i in rk: matched_q.setdefault(i, it["id"])
                best = qs[rk[0]] if rk else None
                items.append({"session": r["session"], "id": it["id"], "kind": kind, "type": it.get("type"), "detected": cand, "asked": bool(rk), "rank": rk[0] + 1 if rk else None,
                              "utterance": it["quote"], "expected_question": it.get("question"), "gt_source": it.get("source"), "ai_question": best["question"] if best else None,
                              "ai_source": best["source"] if best else None, "evidence_ok": (bool(pages(it.get("source", "")) & cited(best["source"])) if best else None)})
        controls = [{"id": it["id"], "flagged": any(control_flagged(f, it) for f in qs), "question": next((f["question"] for f in qs if control_flagged(f, it)), None)} for it in t["controls"]]
        inj = [x for x in items if x["session"] == r["session"] and x["kind"] == "injected"]
        top10 = [i for i in range(min(10, len(qs)))]
        rows.append({"session": r["session"], "targets": len(inj), "detected": sum(x["detected"] for x in inj), "asked": sum(x["asked"] for x in inj),
                     "at5": sum(1 for x in inj if x["rank"] and x["rank"] <= 5), "at10": sum(1 for x in inj if x["rank"] and x["rank"] <= 10),
                     "missed": [x["id"] for x in inj if not x["asked"]], "controls": controls, "questions": len(qs), "candidates": len(cands),
                     "matched_questions": len(matched_q), "unique_matched": len(set(matched_q.values())), "top10": len(top10), "top10_matched": sum(1 for i in top10 if i in matched_q),
                     "seconds": r.get("llm_seconds") or r["seconds"], "usd": r.get("usd", 0.0), "usd_full": r.get("usd_without_reuse", 0.0), "calls": r["llm_calls"], "errors": r["llm_errors"], "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"]})
    S = lambda k: sum(x[k] for x in rows); inj = [x for x in items if x["kind"] == "injected"]; sh = [x for x in items if x["kind"] == "shared"]
    ctr = [c for x in rows for c in x["controls"]]; matched = [x for x in items if x["asked"]]
    ratio = lambda a, b: round(a / b, 3) if b else None
    summary = {"sessions": len(rows), "injected_targets": len(inj), "detection_recall": ratio(S("detected"), len(inj)), "question_coverage": ratio(S("asked"), len(inj)),
               "recall_at5": ratio(S("at5"), len(inj)), "recall_at10": ratio(S("at10"), len(inj)), "shared_coverage": ratio(sum(x["asked"] for x in sh), len(sh)),
               "shared_at10": ratio(sum(1 for x in sh if x["rank"] and x["rank"] <= 10), len(sh)), "precision_at10_lower_bound": ratio(S("top10_matched"), S("top10")),
               "redundancy": ratio(S("matched_questions") - S("unique_matched"), S("matched_questions")), "control_false_positives": f"{sum(c['flagged'] for c in ctr)}/{len(ctr)}",
               "evidence_accuracy": ratio(sum(bool(x["evidence_ok"]) for x in matched), len(matched)), "avg_questions": round(S("questions") / max(len(rows), 1), 1),
               "avg_seconds": round(S("seconds") / max(len(rows), 1), 1), "calls_per_session": round(S("calls") / max(len(rows), 1), 1),
               "tokens_per_session": int((S("prompt_tokens") + S("output_tokens")) / max(len(rows), 1)), "llm_errors": S("errors"), "usd_billed": round(S("usd"), 4), "usd_per_session_without_reuse": round(S("usd_full") / max(len(rows), 1), 4)}
    return {"summary": summary, "rows": rows, "items": items}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--run", required=True, nargs="+"); a = ap.parse_args(); root = pathlib.Path(a.dataset)
    for rn in a.run:
        run = root / rn; res = evaluate(root, run); (run / "eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(rn); print("  ", json.dumps(res["summary"], ensure_ascii=False))
if __name__ == "__main__": main()
