from qa_lab.qna_bench.live_ours import may_close
def q(rank, talk): return {"rank": rank, "talk_quote": talk}

def test_restating_the_right_value_does_not_close_a_wrong_point():
    assert not may_close(q(1, "상담 내용을 바깥 업체로 보냅니다."), "상담 내용은 바깥으로 보내지 않습니다.")

def test_an_open_correction_closes_it():
    assert may_close(q(1, "인원은 30명입니다."), "아, 정정하겠습니다. 인원은 35명입니다.")

def test_nothing_closes_on_the_words_that_raised_it():
    assert not may_close(q(2, "새벽에도 상담원이 상주합니다."), "새벽에도 상담원이 상주합니다.")

def test_a_later_explanation_can_close_other_questions():
    assert may_close(q(2, "만족도 목표는 4.5점입니다."), "작년 4.3점에서 대기 개선분을 더해 4.5점으로 잡았습니다.")
