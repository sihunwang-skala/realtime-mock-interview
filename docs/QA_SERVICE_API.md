# qa-service 연동 (백엔드용) — 2026-12-01

## 연결 정보
| 항목 | 값 |
|---|---|
| 백엔드 `QA_BASE_URL` | `http://qa-service:8080` (namespace `g3-1`의 서비스. **배포됨**. 백엔드 Pod 적용 여부는 미확인) |
| 인증 | 모든 요청에 `X-QA-Token` (대소문자 무관 → 백엔드의 `X-Qa-Token` 그대로 가능) |
| `QA_TOKEN` | 16자 이상, 양쪽이 같은 값. k8s Secret에만 |
| `talk_id` | 엔진 받아쓰기 세션 번호(`liveId`) |

## 호출 순서
1. **`POST /api/talk/start` — 반드시 첫 번째.** (중계 `#157`에 반영됨)
2. `POST /api/talk/chunk` (발표 중, 여러 번)
3. `POST /api/talk/end` (녹화 종료)
4. `POST /api/qa_materials` (시작 뒤 아무 때나, 여러 번)

### 1. 시작
```json
{"talk_id": "abc123def456", "rfp_text": "RFP 글", "proposal_text": "제안서 글",
 "llm": "openai:gpt-6-luna", "helper": "same", "messages": ["꼭 전달할 메시지"]}
```
- 필수: `talk_id`. 나머지는 생략 가능(`llm` 기본 `openai:gpt-6-luna`).
- **`proposal_text`는 비어 있어도 시작합니다**(2026-12-02). 제안서가 없으면 발표 자료 글을 이 자리에 넣어 보내 주세요. 그것도 없으면 비워 두면 되고, 응답에 `proposal_missing: true`가 붙습니다. 이때 발표가 끝난 뒤 **전사문이 제안서 자리를 대신**하고 RFP는 그대로 채점 기준입니다. 빠지는 것: 제안서와 발표가 서로 다른 곳을 찾는 질문, 발표가 제안서에서 빠뜨린 항목, 제안서를 근거로 든 채점. RFP와 발표를 맞춰 보는 질문은 그대로 나옵니다. 화면은 `proposal_missing`이면 "제안서를 올리면 질문이 더 정확해져요"를 보여 줄 수 있습니다.
- 부르는 시점: 녹화 시작(`liveId`를 받은 직후).

### 2. 발표 조각 (백엔드가 지금 보내는 모양 그대로)
```json
{"talk_id": "abc123def456", "text": "새로 확정된 글", "start": 20.0, "end": 45.3}
```
- 같은 `start`·`end`를 다시 보내면 무시. 같은 구간에 다른 글이면 409 `chunk_conflict`.
- 같은 `start`에 `end`가 늘어나고 앞 글로 시작하는 글이 오면(못 보낸 것으로 알고 이어 붙인 재전송) **늘어난 부분만** 반영합니다.
- `start`·`end` 대신 `seq`(0부터 순서대로)를 써도 됩니다.

### 3. 종료 (백엔드가 지금 보내는 모양 그대로)
```json
{"talk_id": "abc123def456", "transcript": "전체 전사", "chunks": 12, "failed_chunks": 0, "skipped_chunks": 0}
```
- `transcript` 또는 `text`. 두 번 보내도 발표 후 작업은 한 번만 합니다.
- `failed_chunks + skipped_chunks > 0`이면 **'발표에서 빠뜨렸다'는 질문을 만들지 않습니다** (빠진 녹음에 있었을 수 있음).

### 4. 질문 재료
```json
{"talk_id": "abc123def456", "qa_materials": [ "…엔진이 준 항목 그대로…" ]}
```
- 발표 전 문서 재료(엔진 #150)와 리포트 재료를 각각 보내면 **`key`로 합칩니다.** 빈 목록도 정상입니다.

## 응답
성공(200):
```json
{"ok": true, "talk_id": "abc123def456", "duplicate": false, "next_seq": 0, "ended": false, "missing_pieces": 0,
 "stage": "발표 듣는 중", "done": false, "n": 17, "by_rank": {"1": 1, "2": 12, "3": 3, "4": 1}, "errors": []}
```
`ready`는 **종료 뒤 물을 수 있는 질문이 3개 이상**이라는 뜻입니다(연습 시작 알림 기준). 조각 없이 전체 글로 종료하면 빠른 질문을 먼저 만들어, 두 샘플 1회 측정에서 약 3.5초에 `true`가 됐습니다. `GET /api/live_questions`에도 있습니다.
`ok`는 **접수**했다는 뜻이며 처리 완료는 `done`입니다. 재료 응답에는 `received`, `ignored`가 있고 `duplicate`는 없습니다.

| HTTP | `code` | 뜻 |
|---|---|---|
| 401 | `unauthorized` | 토큰 없음·틀림 |
| 409 | `unknown_talk` | **start를 안 불렀거나**, 서버가 재시작됨 → start부터 다시 |
| 409 | `talk_exists` / `chunk_conflict` / `seq_conflict` / `ended` | 앞 요청과 모순 |
| 409 | `out_of_order` | `seq` 방식에서 순서 어긋남 (`expected_seq`) |
| 429 | `too_many_talks`, `too_many_tickets` | 동시 발표 40개 초과 · 한 발표의 안 쓴 접속권 5개 초과(120초 뒤 만료되니 잠시 뒤 다시) |
| 422 · 400 · 413 | `bad_*`, `no_talk`, `too_long` | 요청 형식 |
| 429 · 503 | `too_many_talks`(40개) · `no_model_key` | 서버 상태 |

## 음성 문답
`POST /api/talk/{talk_id}/ticket` → 화면용 일회용 접속권(120초) / `GET /api/talk/{talk_id}/answers` → 문답 기록.
화면 연결 형식: [QA_VOICE_PROTOCOL.md](QA_VOICE_PROTOCOL.md)

## 그 밖
- `GET /api/live_questions?talk_id=…` — 상태와 순위 질문 목록 / `DELETE /api/talk/{talk_id}` — 자료 삭제 / `GET /health` (인증 없음)
- 발표는 **메모리에만** 있습니다: 서버 1개(replica 1). 재시작하면 사라지고, 6시간 쓰지 않으면 지웁니다.
- **HTTP/1.1:** Java `HttpClient`는 평문 요청에 HTTP/2 전환 요청을 붙입니다. 반드시 `python -m qa_lab.service`로 실행하세요(`--http h11` 고정). uvicorn 기본 설정은 본문을 잃습니다.

## 실행·배포
```bash
QA_TOKEN=... OPENAI_API_KEY=... python -m qa_lab.service     # 기본 127.0.0.1:8080
docker build -f deploy/Dockerfile -t qa-service .            # ai/qa-lab에서
```
`develop`에 올라가면 `build-qa-service.yaml`이 이미지를 빌드하고, `g3-1-manifests`의 `base/qa-service.yaml`로 배포합니다(2026-12-01 첫 배포 성공). `deploy/k8s.example.yaml`은 참고용 초안입니다.


## 발표평가의 미흡한 순간 → 질문 (`POST /api/talk/delivery`, 2026-12-03)
발표평가(분석 엔진 리포트)가 찾은 **말이 흔들린 순간**을 평가위원이 실제로 물을 법한 질문으로 바꿉니다. 발표 전사(`end`) 뒤에 부릅니다.
```json
{"talk_id": "…", "findings": [{"code": "SLOW_SPEECH", "type": "improve", "start": 12.0, "end": 22.0, "slide": 3, "value": 180,
                                "quote": "기본 단계에 35퍼센트를 배정하고 …"}]}
```
- `findings`는 엔진 리포트의 `findings[]` 그대로입니다. 질문이 되려면 그 구간에 말하던 문장이 필요합니다. **`quote`를 붙여 보내면 그것을 쓰고, 안 붙이면 시각(`start`)으로 찾습니다**: 발표 조각을 `start`·`end`(초)와 함께 보낸 **실시간 녹화**는 서버가 받은 조각에서 그 시각의 문장을 찾습니다(조각 안의 같은 상대 위치의 문장이라 정확히 그 문장과 다를 수 있음). **영상 업로드**처럼 조각의 시각이 없는 발표는 `quote`가 없으면 질문이 되지 않으니(`ignored`), 백엔드가 `words[]`의 시각으로 문장을 붙여 보내거나 엔진이 `quote` 칸을 더해야 합니다.
- 질문이 되는 것: `FAST_SPEECH`·`SLOW_SPEECH`·`MID_PAUSE`·`LONG_SILENCE`·`FILLER`·`QUIET_VOICE`·`TRAILING_DROP` 중 `type`이 `improve`인 것. 시선·몸짓·손짓·얼굴 가림, `hold`는 소리 내어 물을 수 없어 `ignored`로 셉니다.
- 응답: `{"received": 질문으로 쓸 수 있는 수, "ignored": 건너뛴 수, …상태}`. 질문은 뒤에서 만들어지며 `GET /api/live_questions`에서 `kind: "발표보완"`, `delivery: {code, label, slide, start, end}`로 보입니다. 순위는 2(중요)이고 한 바퀴에 두 번 나옵니다.
- 질문의 모양: 그 순간을 가볍게 한 번 짚고(훈계 없이) **그 부분의 핵심 한 가지**(근거·수치·방법)를 묻습니다. 장 전체를 다시 설명하라고 하지 않습니다. 예: "단계별 차시 비중을 말씀하실 때 말씀이 느려지셨는데, 기본 단계에 35%를 배정한 기준은 무엇인가요?"
- 코드가 확인하는 것: 질문이 그 순간의 말과 낱말이 겹침, 숫자는 발화·자료에 있는 것만, 한 문장 10~130자, 온전한 한국어.
- **꼬리질문에도 이어집니다.** 지금 묻는 질문과 관련된 미흡한 순간이 있으면 꼬리질문이 그 순간을 한 번 짚습니다(관련 없으면 쓰지 않음).
- 오류: `422 bad_findings`(목록이 아님).
