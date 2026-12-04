
def test_a_question_comparing_the_materials_with_the_rfp_is_answered_with_both_sides():
    from qa_lab.core.prepared_answers import SYS
    assert "둘 다 quotes에" in SYS and "차이의 이유나 의도가 자료에 없으면" in SYS         # both sides are quoted, an intent that is not in the materials is not made up
    assert "[RFP]는 요구 조건이지 업체의 답이 아니다" in SYS                              # the RFP is still not the company's answer
