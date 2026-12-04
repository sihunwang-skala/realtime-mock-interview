"""Benchmark harness: the generators must never see the answer key, and the matcher must not accept an unrelated question."""
import pathlib, re
from qa_lab.qna_bench.evaluate import match, control_flagged, pages
from qa_lab.qna_bench.common import Finding, dedup_and_rank, overlap

ROOT = pathlib.Path(__file__).resolve().parents[1] / "qa_lab" / "qna_bench"

def test_generators_never_reference_the_answer_key():
    for f in ("data.py", "common.py", "systems.py", "run.py", "cloud.py"):
        assert not re.search(r"ground_truth|answer_key|load_truth|evaluate", (ROOT / f).read_text()), f

def test_match_needs_same_statement_and_same_point():
    item = {"id": "x", "quote": "예산은 총 50억 원으로 편성하겠습니다.", "question": "자료의 40억 원과 다른 50억 원의 근거는 무엇입니까?", "expected": "40억 원"}
    good = {"utterance": "예산은 총 50억 원으로 편성하겠습니다.", "type": "mismatch", "question": "예산을 50억 원이라고 하셨는데 자료의 40억 원과 다른 이유는 무엇입니까?", "evidence": ""}
    assert match(good, item)
    assert not match({**good, "question": "홍보 일정은 어떻게 되나요?"}, item)
    assert not match({**good, "utterance": "강사는 학급마다 배치합니다."}, item)

def test_withdrawn_value_flagged_as_error_is_a_false_positive():
    item = {"id": "x-1", "quote": "총 7회, 아 9회입니다.", "discarded": r"7\s?회"}
    assert control_flagged({"utterance": "총 7회, 아 9회입니다.", "type": "clarify", "question": "7회가 맞습니까?"}, item)
    assert not control_flagged({"utterance": "총 7회, 아 9회입니다.", "type": "clarify", "question": "9회 구성은 어떻게 운영합니까?"}, item)

def test_pages_and_dedup():
    assert pages("PPT 1, 10; RFP PDF 4~5, 16 (인쇄 2~3, 14)") == {"PPT 1", "PPT 10", "RFP p.4", "RFP p.5", "RFP p.16"}
    fs = [Finding("a 문장", "mismatch", "예산 근거는 무엇인가요?"), Finding("a 문장", "clarify", "예산의 근거는 무엇인가요?")]
    assert len(dedup_and_rank(fs)) == 1

def _fake_post(calls):
    def post(body):
        calls.append(body)
        return 200, {"choices": [{"message": {"content": '{"findings": []}'}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 200}}
    return post

def test_identical_request_is_billed_once_and_the_cap_stops_spending(tmp_path):
    import pytest
    from qa_lab.qna_bench.cloud import OpenAIBackend, Spend, BudgetExceeded
    calls = []; sp = Spend(tmp_path / "spend.json", 3.0); b = OpenAIBackend("gpt-6.2-sol", sp, tmp_path / "cache", post=_fake_post(calls))
    a, c = b.call("s", "u"), b.call("s", "u")
    assert len(calls) == 1 and a["usd"] == pytest.approx((1000 * 2 + 200 * 10) / 1e6) and c["cached"] and c["usd"] == 0
    tight = OpenAIBackend("gpt-6.2-sol", Spend(tmp_path / "spend.json", 0.01), tmp_path / "cache", post=_fake_post(calls))
    with pytest.raises(BudgetExceeded): tight.call("s", "a new request")
    assert len(calls) == 1                                  # refused BEFORE sending
    with pytest.raises(ValueError): OpenAIBackend("unknown-model", sp, tmp_path, post=_fake_post(calls))

def test_reuse_windows_do_not_shift_across_paragraphs():
    from qa_lab.qna_bench.systems import reuse_windows
    a = "하나입니다. 둘입니다.\n\n셋입니다. 넷입니다. 다섯입니다."; b = "하나입니다. 새 문장입니다. 둘입니다. 또 하나입니다.\n\n셋입니다. 넷입니다. 다섯입니다."
    assert reuse_windows(a)[-1] == reuse_windows(b)[-1]

def test_multi_page_citation_counts():
    from qa_lab.qna_bench.evaluate import cited
    assert cited("RFP p.14, PPT 7") == {"RFP p.14", "PPT 7"} and cited("발표 발언") == set()

def test_dropped_connection_is_retried_and_counted_against_the_cap(tmp_path, monkeypatch):
    import httpx
    from qa_lab.qna_bench import cloud
    monkeypatch.setattr(cloud.time, "sleep", lambda s: None)
    n = []
    def flaky(body):
        n.append(1)
        if len(n) == 1: raise httpx.ReadTimeout("slow")
        return 200, {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}
    sp = cloud.Spend(tmp_path / "spend.json", 3.0)
    cloud.OpenAIBackend("gpt-6.2-sol", sp, tmp_path / "c", post=flaky).call("s", "u")
    assert len(n) == 2 and sp.d["unconfirmed_calls"] == 1 and sp.d["unconfirmed_usd"] > 0
