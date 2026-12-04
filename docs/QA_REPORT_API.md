# 질의응답 리포트 · 평가위원 — 백엔드·화면 연동 안내

Q&A 서버 쪽만 구현돼 있습니다. **백엔드 중계와 화면은 아직 없습니다.** 화면 모양은 담당자가 그린 스케치가 기준이며 확정 디자인이 아닙니다.
인증은 기존과 같은 `X-QA-Token`이라 **브라우저가 직접 부르지 않고 백엔드가 중계**합니다.

## 병합하면 바로 바뀌는 것 (연동 전에도)
- 질문 음성이 위원 6명의 목소리·빠르기로 나옵니다.
- 위원 에이전트가 질문 준비에 참여합니다(`QA_PANEL=0`이면 끔).
- 항목의 `answer_fixed`·`stt_uncertain`: 받아쓰기가 소리만 비슷한 낱말로 잘못 적은 곳을 리포트 만들 때 고친 글(없으면 `null`)과, 복원하지 못한 구절 목록입니다. `answer`는 받아쓴 원문 그대로이고, 채점은 고친 글로 하며 불확실한 구절은 감점하지 않습니다. 숫자·단위·날짜·부정 표현은 고치지 않고, 어긋나면 그 한 곳만 건너뜁니다. 화면에서 원문과 같이 보여 주면 좋고, 안 써도 깨지지 않습니다.
- 항목의 `proposal_gap`: 답은 정확해도 질문이 요구한 것 중 제안서·계획에 근거가 아직 없는 부분(한 문장). 답을 깎는 말이 아니라 제안 보완점이라서 `improve`와 따로 둡니다. 없으면 빈 글자(화면에서 안 써도 깨지지 않습니다).
- 외부 자문 평가위원은 학술 논문(OpenAlex, 인용 20회 이상 저널·학회 논문)을 바탕으로 한 질문도 준비합니다. 발표 전·중에 뒤에서만 찾고(답변 뒤 시간에는 영향이 없음), 밖으로 나가는 것은 영어 일반 학술 검색어뿐입니다(한글·숫자·자료 속 이름이면 보내지 않음). `QA_EXTERNAL=0`이면 끔. 그 질문의 항목에는 `external`(`title`, `authors`, `year`, `venue`, `doi`, `cited_by`, `paper_quote`, `finding`)이 더해지고, 없으면 `null`입니다.
- 같은 발표를 다시 연습하면 틀리거나 부족했던 질문이 다시 나옵니다(서버 메모리에만 있어 재배포하면 지워짐).
- 연습이 끝날 때마다 답변을 채점합니다(리포트를 안 봐도 모델 호출이 생김). 바로 다시 시작하면 첫 질문 전에 앞 채점을 최대 3초 기다립니다.
- 연동 전의 화면은 새 위원 `people`·`external`이 물으면 'AI 평가위원'으로 표시합니다. 그 밖의 음성 연결 형식은 그대로입니다.

## 백엔드
### 1. 리포트 가져오기 `GET /api/talk/{talk_id}/report?practice=N`
`practice`를 빼면 마지막 연습입니다. 끝난 연습이 없으면 404 `no_report`, 발표가 없으면 409 `unknown_talk`.
`status`가 `grading`이면 1~2초 뒤 다시 부릅니다(시험에서 4~9초). `failed`면 만들지 못한 것입니다.

```jsonc
{ "ok": true, "talk_id": "…", "practice": 1, "practices": [1], "practiced_at": "2026-12-02T03:10:00+00:00",   // 연습이 끝난 시각(UTC, 채점을 시작한 때). 화면에서 한국 시간으로 바꿔 보여 줘야 함
   "practice_dates": {"1": "2026-12-02T03:10:00+00:00"}, "status": "ready",
  "summary": { "verdicts": {"맞음":0,"부분 맞음":3,"틀림":1,"모름":2}, "avg_seconds": 21.4,
               "answers": 6, "first": 6, "followups": 0, "interjections": 0, "graded": 6 },   // could_not_answer(모름 개수)도 옴. 결론부터 답함·근거 유무는 판정하지 않음(근거는 질문이 요구할 때만 아쉬운 점에 적힘)
  "roster": [ { "key": "tech", "name": "기술 평가위원", "looks_at": "구조, 개발, …", "voice": "echo", "asked": 4 } ],   // 평가위원 6명 전부(고정 순서). asked = 이번 연습에서 이 위원이 한 질문·꼬리질문·끼어들기 수(0이면 질문 안 한 위원). 카드(evaluators)는 질문한 위원만
  "evaluators": [ {  "key": "tech", "name": "기술 평가위원", "verdict": "흔들림",   // 잘 받아냄 | 흔들림 | 막힘 | 평가하지 못함
                    "questions": 3, "followups": 0, "interjections": 0, "good": ["…"], "improve": ["…"] } ],
  "sets": [ { "n": 1, "evaluator": "tech", "status": "보통",                      // 충분 | 보통 | 약함 | 답변 없음 | 평가하지 못함
              "followups": 1, "interjections": 0, "talk_seconds": 168.0,   // 대화 시간: 질문을 읽기 시작해서 마지막 답변이 끝날 때까지(초). 재지 못했으면 null
              "items": [ { "n": 1, "kind": "question",                            // question | followup | interjection
                           "label": "질문", "question": "…", "answer": "…", "verdict": "부분 맞음", "tags": [], "seconds": 21.0,
                           "good": "…", "improve": "…", "better_answer": "",     // 빈 글자 = 자료에서 예시 답을 못 만듦
                           "needs_check": false, "proposal_gap": "", "answer_fixed": null, "stt_uncertain": [], "evidence": [{"source":"제안서","quote":"…"}],
                           "lens": "성능·안정성", "external": null, "mine": false, "review": false, "interrupt_kind": null } ] } ],
  "unanswered": [ { "question": "…", "kind": "followup", "reason": "답 못함", "ref": "3-2", "evaluator": "security" } ],  // 답 못함(모름) | 답변 없음 | 받아쓰기 실패 | 시간이 없어 묻지 못함(ref 없음). items에도 ref가 있고, evaluators에는 looks_at(보는 것)이 있음
  "coming_back": { "next": [ {"question":"…","reason":"틀렸거나 부족했던 질문","from_practice":2,"correct":0,"need":2} ], "later": [], "done": [] },
  "review_state": { "practice": 1, "items": { } } }
```
채점 전이거나 평가에 실패한 답은 `verdict`가 `null`입니다.

### 2. 다음 회차에 넣기·빼기 `POST /api/talk/{talk_id}/next_round`
`{"add": ["질문"], "remove": []}` (각 20개, 질문 500자까지) → `coming_back`, `review_state`

### 3. 기록 이어 가기 (꼭 필요)
`review_state`와 리포트를 **발표별로 저장**하고, 다음에 `/api/talk/start`를 보낼 때 `review_state`를 그대로 넣습니다. 안 넣으면 재배포·만료 뒤에 기록이 사라집니다. 리포트도 Q&A 서버에는 최근 20회, 메모리에만 있습니다.
- `next_round`를 부른 뒤 받은 `review_state`도 저장합니다.
- 이미 시작된 `talk_id`에는 `review_state`가 적용되지 않습니다.

## 화면
- `qaConfig.ts` 위원 목록: `business` 사업·관리, `tech` 기술, `security` 보안·법규, `price` 가격·구매, `people` 인력·지원, `external` 외부 자문 (각 "평가위원").
- 리포트 탭: 위원별 카드 / 요약 다섯 칸(**맞음, 부분 맞음, 틀림, 모름, 평균 답변 시간**) / 질문과 꼬리질문 묶음(`sets`) / 답하지 못한 질문 / 다음 회차에 나오는 질문.
- **틀렸거나 부족했던(틀림·부분 맞음·모름) 질문은 `coming_back.next`에 처음부터 자동으로 담깁니다**(리포트를 열자마자 선택돼 있는 게 정상). `+`는 꼬리질문·끼어들기처럼 자동으로 안 담기는 질문을 직접 넣는 용도입니다.
- 질문 옆 `+`는 `next_round`를 부릅니다. **'내 질문' 목록에 넣으면 안 됩니다**('내 질문'은 매 회차 묻습니다).
- `later`, `done`은 숨겨도 됩니다.

### 질의응답 연습 화면 (바꾸고 싶은 모습, 참고용)
- 가운데에 시간 대신 **원**을 둡니다.
- 위에 **위원 6명**을 보여 주고, 말하는 위원에 불이 들어옵니다. 누가 묻는지는 이미 보내는 `QUESTION_STARTED`의 `evaluator`로 알 수 있고, 말하는 중인지는 `AGENT_SPEAKING`으로 알 수 있습니다. 다른 위원이 끼어들 때도 바로 이어 오는 `QUESTION_STARTED`의 `evaluator`를 쓰면 됩니다.
- 참고 스케치: [Figma 캡틴큐](https://www.figma.com/design/oyTfwMwTGeI38Sk9sT6jy9/%EC%BA%AA%ED%8B%B4%ED%81%90?node-id=2699-452&p=f) — 리포트는 '리포트 — 탭 2 질의응답 리포트'. 확정 디자인이 아닙니다.

## 다시 출제 규칙 (Q&A 서버가 처리)
맞음: 2~4회차 뒤 한 번 더, 두 번 맞으면 끝. 부분 맞음·틀림·모름: 바로 다음 회차(맞은 횟수 0). 추가한 질문: 바로 다음 회차.
연습 시간이 짧아 못 물은 것은 이후 회차에 남습니다(한 회차에 최대 8개).
