from qa_lab.contracts import Requirement
from qa_lab.core.interjection import numeric_conflict, prior_conflict

def reqs(*texts): return [Requirement(f"R{i}", t, 2) for i, t in enumerate(texts)]

def test_different_items_with_the_same_unit_are_not_compared():
    r = reqs("신규 채용 인원은 총 40명으로 한다.", "배송 완료까지 걸리는 시간은 48시간 이내로 한다.", "수수료 비율은 매출의 5% 이내로 한다.")
    assert not numeric_conflict("기존 상담 인력 12명을 먼저 배치하겠습니다.", r)
    assert not numeric_conflict("직원 교육 시간은 6시간으로 계획했습니다.", r)
    assert not numeric_conflict("재구매 고객 비율은 20%를 목표로 합니다.", r)

def test_sharing_words_elsewhere_in_the_sentence_is_not_enough():
    r = reqs("배송 센터 운영 계획에는 야간 근무자 8명을 둔다.")
    assert not numeric_conflict("배송 센터 운영 계획에 따라 주간 상담원 3명을 둡니다.", r)

def test_ranges_name_positions_not_amounts():
    r = reqs("전체 실습 과정은 20차시 이상으로 구성한다.")
    assert not numeric_conflict("실습 과정은 3차시부터 5차시까지 장비를 다룹니다.", r)

def test_same_item_with_a_different_value_is_reported():
    assert numeric_conflict("상담 인력 9명이 담당합니다.", reqs("상담 인력 12명을 배치한다."))
    assert numeric_conflict("배송 완료 시간은 평균 72시간입니다.", reqs("배송 완료 시간은 48시간 이내이어야 한다."))
    assert numeric_conflict("월 구독료는 3만 원입니다.", reqs("월 구독료는 2만 원 이하로 정한다."))

def test_bounds_and_agreeing_references():
    assert not numeric_conflict("배송 완료 시간은 24시간입니다.", reqs("배송 완료 시간은 48시간 이내이어야 한다."))
    assert not numeric_conflict("상담 인력 12명을 둡니다.", reqs("상담 인력 12명을 배치한다.", "작년 상담 인력 7명이 근무했다."))

def test_coded_items_stay_apart():
    assert not numeric_conflict("제품A형 판매 목표는 300개입니다.", reqs("제품B형 판매 목표는 500개 이상이다."))

def test_earlier_answers_use_the_same_rule():
    assert prior_conflict("상담 인력 9명으로 운영합니다.", ["상담 인력 12명으로 운영합니다."])
    assert not prior_conflict("배송 기사 9명으로 운영합니다.", ["상담 인력 12명으로 운영합니다."])
