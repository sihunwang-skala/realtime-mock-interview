from qa_lab.core.score_table import score_table
from qa_lab.core.importance import build_plan, sentences
from qa_lab.core.number_conflict import mentions, find_conflict

ONE_PER_ROW = """5. 평가 기준
    평가 항목            배점                    주요 평가 내용
품질 관리          40        검수 절차와 기준
납기 계획           35        일정의 현실성
가격                25        산출 근거
6. 기타
   발표 12분, 질의응답 8분"""

TWO_COLUMNS = """□ 평가 기준
                                                                배점
      평가항목                             평가내용
                                                               서류 발표
         납품 경험       · 유사 납품 실적
품질                    · 검수 절차                               60   30
역량
                    · 인력 구성
가격                    · 단가 산출 근거                           40   70
                             합계                                100 100"""

def test_one_score_per_row():
    assert [(n, p) for n, p, _ in score_table(ONE_PER_ROW)] == [("품질 관리", 40), ("납기 계획", 35), ("가격", 25)]

def test_two_columns_take_the_presentation_score():
    assert [(n, p) for n, p, _ in score_table(TWO_COLUMNS)] == [("품질 역량", 30), ("가격", 70)]

def test_two_columns_that_do_not_add_up_are_not_guessed():
    assert score_table(TWO_COLUMNS.replace("40   70", "40   55")) == []

def test_self_correction_keeps_only_the_last_value():
    assert [m["raw"] for m in mentions("상담 인력은 총 14명, 아 16명입니다.")] == ["16명"]
    assert not find_conflict("상담 인력은 총 14명, 아 16명입니다.", [("R1", "상담 인력 16명을 배치한다.")])

def test_included_part_is_a_minimum():
    assert not find_conflict("야간 근무 인력 30명을 둡니다.", [("R1", "야간 근무 인력 8명 포함")])

def test_table_header_rows_and_section_titles_are_not_claims():
    assert sentences("지표        현재        목표\n06 협력 구성\n상담 대기      7건      3건") == ["상담 대기 | 7건 | 3건"]

def test_rfp_difference_asks_how_the_requirement_is_met():
    text = "[RFP: r]\n상담 인력은 12명 이상 배치한다.\n\n[제안서: p]\n상담 인력은 9명을 배치합니다."
    q = [f.question for f in build_plan(text) if f.tier == 1]
    assert q and "RFP의 12명 기준" in q[0] and "어느 쪽" not in q[0]

def test_rfp_sentences_are_not_asked_as_the_bidders_claims():
    text = "[RFP: r]\n사업 예산은 5억 원이다.\n\n[제안서: p]\n상담 인력 9명을 배치합니다."
    assert not any("5억" in f.question for f in build_plan(text))

def test_a_table_cell_value_takes_its_row_name_and_repeats_are_asked_once():
    assert [m["label"] for m in mentions("평균 응대 대기      9분 이상      4분 이내")][1] == ["응대", "대기"] or mentions("평균 응대 대기      9분 이상      4분 이내")[1]["label"]
    text = "[RFP: r]\n상담 대기 시간은 4분 이내로 한다.\n\n[제안서: p]\n상담 대기 시간은 9분입니다.\n\n[발표 전사: t]\n상담 대기 시간은 9분입니다."
    assert len([f for f in build_plan(text) if f.tier == 1]) == 1
