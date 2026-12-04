"""The six evaluators of a practice and their voices (names and voices chosen by the owner after listening, 2026-12-01).
Speaking speed is fixed per evaluator: within the owner's range 1.10~1.20 to fit the role, except the price evaluator (tech is 1.10 since 2026-12-02), set to
1.0 (unchanged) after the owner listened (2026-12-01).
Who asks is decided by code from the words of the question; follow-ups and interruptions stay with the same evaluator."""
from __future__ import annotations
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Evaluator:
    key: str; name: str; voice: str; speed: float; looks_at: str

# security·tech·business·price are the keys the screen already knows (frontend qaConfig.ts); people·external are new.
ALL = (Evaluator("business", "사업·관리 평가위원", "onyx", 1.16, "추진 전략, 일정·산출물·위험 관리, 품질, 현업 적용, 성과"),
       Evaluator("tech", "기술 평가위원", "echo", 1.10, "구조, 개발, 데이터, AI, 인프라, 성능, 연계, 운영, 화면"),
       Evaluator("security", "보안·법규 평가위원", "ash", 1.2, "정보보안, 개인정보, 법규·계약 책임, AI 신뢰성"),
       Evaluator("price", "가격·구매 평가위원", "coral", 1.0, "비용 산정, 총소유비용, 구매·계약 조건"),
       Evaluator("people", "인력·지원 평가위원", "fable", 1.15, "투입 인력, 교육·기술이전, 협력·하도급"),
       Evaluator("external", "외부 자문 평가위원", "marin", 1.06, "방법의 타당성과 근거 자료, 공공 감사 관점"))
BY_KEY = {e.key: e for e in ALL}
DEFAULT = "business"
_WORDS = (("security", re.compile(r"보안|개인정보|암호|접근 ?권한|유출|인증|해킹|취약점|법령|법률|법적|저작권|지식재산|라이선스|윤리|편향")),
          ("price", re.compile(r"예산|사업비|비용|금액|단가|가격|원가|인건비|조달|구매|\d+ ?만 ?원|억 ?원")),
          ("people", re.compile(r"인력|인원|채용|이탈|결원|교육|기술 ?이전|매뉴얼|협력사|컨소시엄|하도급|\d+ ?명")),
          ("external", re.compile(r"학술|논문|연구 ?결과|객관적|타당성|공공성|감사원|외부 감사|제3자")),
          ("tech", re.compile(r"기술|서버|시스템|데이터|모델|구성|연동|성능|아키텍처|장애|복구|응답 ?시간")))

def evaluator_of(text: str) -> str:
    return next((k for k, rx in _WORDS if rx.search(text or "")), DEFAULT)

def voice_of(key: str | None) -> str:
    return BY_KEY.get(key or DEFAULT, BY_KEY[DEFAULT]).voice

def speed_of_voice(voice: str | None) -> float:
    return next((e.speed for e in ALL if e.voice == voice), 1.0)
