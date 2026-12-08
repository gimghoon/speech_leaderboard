# 잠깐만요 챌린지 v2 기획서

> **대체됨.** 녹음 없는 안인 [`proposal_v3.md`](proposal_v3.md)가 이 문서를 대체한다(2026-12-08). 과제 정의(2장), 평가기 검증(4.4), 비교군 상세(6장)는 v3에서 이 문서를 참조한다.

**생각하며 말하는 한국어 화자의 긴 멈춤을 기다려 주고, 정말 말이 끝났을 때는 빨리 알아차리는가?**

v1 초안(`../../hold_my_turn_challenge_draft.md`)은 이 문서로 대체한다. 주제는 그대로 두고, 2일 일정, Whisper 허용, 이미 공개된 한국어 평가 자료를 반영해 데이터·평가·모델 계획을 다시 짰다.

## 0. v1 대비 바뀐 점

| 항목 | v1 | v2 |
|---|---|---|
| 데이터 | 20명 × 400개 녹음, 2인 독립 주석 | 팀 녹음 평가 세트(약 180개) + 공개 한국어 평가 자료 377개 + 4가지 방식으로 자동 생성한 학습 데이터(약 5천 개) |
| Whisper | 금지 | 허용. 자동 라벨, 실시간 전사, Smart Turn(Whisper Tiny 기반)에 사용 |
| 지표 | EAR / Safe@1s / Miss@3s, 5%·5% 통과 기준 | eot-bench와 같은 정책 탐색. 대표 점수는 Lat@5%(Think-Val을 보고 확정). 멈춤 길이별 분석과 화자 단위 유의성 검정 추가 |
| 제출 | 미정 | 코드를 제출하고 운영자가 실시간 입력 환경에서 실행. Test 음성은 비공개 |
| 비교군 | VAD 대기시간 3종 | 규칙 2종 / 일반 사전학습 모델 5종 / 한국어 적응 모델 4종 |

## 1. 문제와 기여

음성 AI는 보통 "몇백 ms 동안 조용하면 말이 끝났다"는 규칙이나 학습된 말차례 판단 모델을 쓴다. 그런데 문제를 풀거나 개념을 설명하는 사람은 생각하느라 **1~3초씩 멈추고**, 문장을 하나 끝낸 뒤 이유를 덧붙인다. 그러면 AI가 말을 끊는다.

| 기존 | 다루는 상황 | 이 프로젝트와의 차이 |
|---|---|---|
| [LiveKit eot-bench](https://github.com/livekit/eot-bench) | 14개 언어, 상담원과의 업무 대화(한국어 377개) | 짧은 업무 요청 위주. **생각하며 설명할 때 생기는 긴 멈춤**은 거의 없음 |
| [TurnBench (SLT 2026)](https://arxiv.org/abs/2608.25218) | 여러 분야의 대화 말차례 | 한국어 특화가 아님 |
| [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) | 23개 언어(한국어 포함) 음성 기반 판단 모델 | 모델이지 한국어 평가 세트가 아님 |

**기여**
1. 한국어로 생각하며 말할 때의 긴 멈춤, 자기 수정, 문장 뒤 설명 추가를 담은 평가 세트와 정답 작성 지침
2. eot-bench와 비교 가능한 실시간 평가기와 리더보드
3. 규칙, 일반 사전학습 모델, 한국어 적응 모델의 비교와, **멈춤 길이·유형별로 어디서 실패하는지**에 대한 분석

## 2. 과제 정의

> 평가 방식은 [eot-bench](https://github.com/livekit/eot-bench)의 `eot_harness/metrics.py`와 **같은 정의**를 쓴다. 우리 평가기로 계산한 VAD 규칙의 Ext-ko 점수가 eot-bench 공개 한국어 수치와 정확히 일치함을 확인했다(Lat@5% 900ms, Lat@10% 700ms, FCR@300ms 58.6%, FCR@600ms 15.2%).

- **단위:** 한 사람의 말차례 안에 있는 **침묵 구간** 하나하나.
  - 정답 주석으로 침묵 구간을 미리 정한다. 마지막 침묵은 `eot`, 그 앞의 침묵은 모두 `hold`.
  - hold는 0.2~5초 길이만 채점한다.
- **질의:** 평가기가 각 침묵 구간 안에서 시작부터 0.1초마다 모델을 호출한다. 3.5초 뒤는 쓰이지 않으므로 생략한다.
  - 모델이 받는 것: **그 시각까지의 음성(과거만, 16kHz)**, 현재 시각, 침묵이 시작된 뒤 지난 시간.
  - 모델이 내는 것: "말이 끝났을 확률" `p`.
  - 미래 음성, 파일 길이, 전사 정답은 주지 않는다.
- **판단 규칙(평가기가 탐색):** 침묵 구간마다 `max(d, p가 처음 θ를 넘은 시각)`에 응답한다. 그 전에 `T`에 도달하면 `T`에 응답한다.
  - `θ` 확률 기준값: 0.00~1.00, 0.01 간격
  - `d` 최소 대기: 0.2~1.0초, 0.1 간격
  - `T` 최대 대기: 1.0~3.5초, 0.5 간격
- **채점:**
  - hold 구간이 응답 시점보다 길면 **잘못 끊음**. 즉 사람이 아직 말을 다시 시작하지 않았는데 AI가 끼어든 경우다.
  - eot 구간은 응답 시점이 곧 **지연**이다(침묵 시작부터 측정, 최대 `T`).
- **말차례 단위 지표(보조):** 한 말차례 안에서 hold가 하나라도 끊겼으면 그 말차례는 끊긴 것으로 센다. v1에서 생각했던 "첫 END" 관점에 해당한다.

## 3. 데이터

### 3.1 평가 세트

| 세트 | 출처 | 규모(목표) | 정답 | 용도 |
|---|---|---|---|---|
| **Think-Test** | 팀 녹음, 카드 묶음 B | 화자 4명 이상 × 30 = **120개 이상** (멈춤 약 250개) | **음성·정답 모두 비공개** | **주 순위** |
| Think-Val | 팀 녹음, 카드 묶음 A | 화자 2명 이상 × 30 = 60개 이상 | 공개 | 판단 규칙 선택, 결합 가중치 보정, 오류 분석 |
| Ext-ko | [eot-bench-data](https://huggingface.co/datasets/livekit/eot-bench-data) `ko` | 377개 | 공개(원 제작자 라벨) | 외부 일반화 테스트. 평가기 검증용 |

- **화자·카드 분리:** Think-Val과 Think-Test는 화자와 카드 묶음이 겹치지 않는다.
- **화자가 3명뿐이면:** Val 1명, Test 2명으로 줄이고, 신뢰구간이 넓다는 점을 결과에 명시한다.
- **학습 금지:** Think-Test와 Ext-ko는 학습에 쓰지 않는다. Think-Val은 판단 규칙과 결합 가중치처럼 **파라미터 몇 개를 맞추는 데만** 쓸 수 있고, 쓴 경우 신고한다.
- **Ext-ko에서 확인할 것:** 정답 종료 뒤에 남은 음성 길이를 확인한다. 4초보다 짧으면 eot-bench 평가기의 처리 방식을 그대로 따른다.

### 3.2 학습 데이터 Train-auto (자동 생성, 약 5천 개)

정답을 사람이 달 수 없으므로, **정답을 알고 있는 방식으로 만든다**. 네 가지 출처를 쓰고, 출처별로 효과를 따로 비교한다(6.4).

| 출처 | 만드는 방법 | 담기는 상황 | 규모 |
|---|---|---|---|
| T1 실제 멈춤 | MINDS-14 ko 자동 라벨 중 `eot_timing=auto_consistent`인 것만 사용. 8kHz를 16kHz로 변환 | 실제 머뭇거림(소수), 전화 음질 | 약 190개 |
| T2 문장 중간 쉼 | [Zeroth-Korean](https://www.openslr.org/40/)(낭독, 16kHz) 문장에서 Whisper 단어 시각으로 문장 중간 경계 1~2곳을 골라 침묵을 넣음 → HOLD | 생각하느라 문장 중간에 멈춤 | 약 2,000개 |
| T3 문장 뒤 덧붙임 | 같은 화자의 두 문장을 침묵을 두고 이어 붙임. 첫 문장 뒤 침묵은 HOLD, 마지막 뒤는 END | 문장이 끝났는데 이어 말함(가장 어려운 유형) | 약 2,000개 |
| T4 합성 머뭇거림 | 대형 언어모델로 "음…", "아니,", [쉼] 표시가 들어간 한국어 설명문을 만들고, 한국어 음성 합성(TTS)으로 읽힘. [쉼] 위치에 침묵 삽입 | 필러, 자기 수정 | 500~1,000개 |

- **공통 처리:**
  - 넣는 침묵 길이는 0.2~3초에서 로그 균등하게 뽑는다. Think-Val이 모이면 실제 분포에 맞게 다시 가중한다.
  - 침묵 구간은 디지털 무음 대신 원본의 앞부분 배경음으로 채운다.
  - 마지막 말 뒤에는 최소 4초를 둔다.
  - 일부 샘플에는 종료 뒤 생활 소음을 섞는다.
- **추가 학습 자료:** Smart Turn을 미세조정할 때는 원래 모델이 쓴 공개 학습 데이터([smart-turn-data](https://github.com/pipecat-ai/smart-turn)) 일부를 섞어서, 다른 언어에서 배운 능력을 잊지 않게 한다.
- **확인 필요:**
  - Zeroth-Korean의 라이선스(CC BY 4.0으로 알려짐)
  - TTS 모델 후보의 한국어 품질과 라이선스

### 3.3 녹음과 정답

녹음과 주석은 `docs/recording_protocol.md`, `docs/annotation_guideline.md`를 따르고, 도구는 `tools/`에 있다. Test는 2차 확인을 거치고, 전체의 20%는 두 사람이 독립 주석해 일치도를 보고한다.

## 4. 평가 지표

### 4.1 판단 규칙 탐색과 대표 점수

평가기는 2장의 `(θ, d, T)` 격자 5,454개 규칙을 모두 계산한다. 녹음은 정답 종료 뒤 4초 이상이 보장되므로 최대 `T` 3.5초까지 관찰할 수 있다.

각 규칙마다 다음 값을 계산한다.

- **FCR** = 잘못 끊긴 hold 구간 수 ÷ 채점 대상 hold 구간 수
- **Latency** = eot 구간의 평균 지연. 끝까지 응답하지 않으면 `T`로 넣는다. p90도 함께 기록한다.

| 지표 | 의미 | 방향 |
|---|---|---|
| **Lat@5%** (대표, 잠정) | FCR ≤ 5%인 규칙 중 가장 짧은 평균 지연 | ↓ |
| Lat@10% | FCR ≤ 10%인 규칙 중 가장 짧은 평균 지연 | ↓ |
| FCR@600ms / FCR@300ms | 평균 지연이 그 이하인 규칙 중 가장 낮은 FCR | ↓ |
| Fixed | 참가자가 Think-Val로 미리 고른 규칙 하나를 Test에 그대로 적용한 FCR과 지연 | 참고 |
| FCR 하한 | 3.5초를 넘는 hold 구간의 비율. 최대 대기 때문에 어떤 모델도 피할 수 없다 | 표시만 |
| RTF | 처리 시간 ÷ 음성 길이 (Colab T4 기준) | 1 미만 필수 |

**대표 점수 확정 절차:** Think-Val에서 기준 모델들을 돌렸을 때 FCR 5%를 만족하는 규칙이 하나도 없으면, 대표 점수를 Lat@10%로 바꾼다. 이 결정은 **Think-Test를 열기 전에** 고정한다.

### 4.2 분석 지표

- **멈춤 길이별 생존율:** Lat@5% 규칙에서 HOLD 멈춤이 끊기지 않고 지나간 비율을 길이 구간별로 계산한다(0.2~0.5 / 0.5~1 / 1~2 / 2~3초). "긴 생각 멈춤에 강한가"를 직접 보여 주는 핵심 그림이다.
- **유형별 FCR:** 태그별(긴 멈춤, 자기 수정, 문장 뒤 설명 추가, 필러, 종료 후 소음)로 계산한다. 분모도 함께 쓴다.
- **FCR-지연 곡선:** 모델마다 하나씩 리더보드 상세 화면에 그린다.

### 4.3 신뢰도

- 모든 점수에 **화자 단위 반복 표본추출(bootstrap, 1,000회) 95% 신뢰구간**을 붙인다.
- 두 모델을 비교할 때는 같은 표본으로 둘 다 다시 계산하는 **짝지은 bootstrap**으로 "A가 B보다 나을 확률"을 표시한다. 이 확률이 95% 미만이면 순위표에 "차이 불확실"로 표시한다.
- 곡선 지표는 평가 세트에서 가장 좋은 규칙을 고르기 때문에 낙관적이다. 그래서 Fixed를 나란히 공개한다.

### 4.4 평가기 검증

같은 모델을 우리 평가기로 Ext-ko에 돌린 결과를 [eot-bench](https://github.com/livekit/eot-bench) 한국어 공개 수치와 대조했다(2026-12-08).

| 모델 | 출처 | Lat@5% | Lat@10% | FCR@300ms | FCR@600ms |
|---|---|---|---|---|---|
| VAD 침묵 규칙 | eot-bench | 900ms | 700ms | 58.6% | 15.2% |
| VAD 침묵 규칙 | **우리 평가기** | 900ms | 700ms | 58.6% | 15.2% |
| Smart Turn v3.2 | eot-bench | 734ms | 586ms | 30.1% | 9.7% |
| Smart Turn v3.2 int8 (CPU) | **우리 평가기** | 725ms | 573ms | 23.6% | 9.7% |
| Smart Turn v3.2 fp32 (GPU) | **우리 평가기** | 730ms | 548ms | 26.2% | 9.7% |

- **VAD 규칙:** 완전히 일치한다. 지표 정의와 판단 규칙 탐색이 같다는 뜻이다.
- **Smart Turn:** 대표 점수(Lat@5%)는 10ms 이내, FCR@600ms는 일치한다.
- **FCR@300ms 차이:** 3.9~6.5%p 차이가 난다. 이 점수는 평균 지연이 300ms 경계에 거의 붙어 있는 규칙에서 정해진다(평균 지연 0.299초). 그래서 확률값이 조금만 달라도 크게 변한다. 같은 모델의 int8과 fp32 사이에서도 2.6%p가 차이 난다.
- **남은 원인 후보:** eot-bench 쪽 Smart Turn 실행 방식(모델 버전, 음성 자르기)의 세부 차이로 보인다. 대표 점수에는 영향이 작아 그대로 진행한다.
- **공식 G1:** CPU용 int8 모델(`v3.2-cpu`)로 정한다.

## 5. 제출과 실시간 평가기

```python
class Detector:                                         # evaluator/api.py
    max_audio_sec = None                                # 예: 8 → 마지막 8초만 받음
    def reset(self) -> None: ...                        # 말차례마다 호출
    def predict(self, audio, t, silence_dur) -> float:  # audio = [0, t) 구간 16kHz, 읽기 전용
```

- 평가기는 침묵 구간 안에서만, 0.1초마다 `predict`를 부른다. 미래 음성은 넘기지 않는다.
- 실행: `python -m evaluator.run` → 채점: `python -m evaluator.score` → 집계: `python -m evaluator.leaderboard`.
- **Think-Val과 Ext-ko:** 공개 평가기로 참가자가 직접 실행한다.
- **Think-Test:** 운영자가 Colab에서 제출 코드를 실행한다. 제한 시간은 Think-Test 전체 기준 T4에서 15분이다.
- **제출:** GitHub 이슈 양식에 저장소, 커밋 해시, 외부 데이터·모델 출처, Think-Val로 고른 규칙을 적는다.

## 6. 비교군과 모델 개선

### 6.1 규칙 기반

| ID | 방법 | 설명 |
|---|---|---|
| R1 | Silero VAD 침묵 규칙 | `p_end`를 항상 1로 둔다. 규칙 탐색이 곧 0.3초/0.6초/1.2초 같은 대기시간 비교가 된다 |
| R2 | **한국어 종결어미 규칙** | 실시간 Whisper 전사의 마지막 어절이 종결어미(-다, -요, -까, -죠, -네 등)로 끝나면 `p_end`를 높게, 아니면 낮게 준다 |

R2는 한국어가 동사로 끝나는 언어라는 점을 이용한 아주 싼 기준이다. "답은 3입니다. [쉼] 왜냐하면…" 같은 문장 뒤 덧붙임에서는 실패할 것으로 예상하며, 그 실패 자체가 분석 대상이다.

### 6.2 일반 사전학습 모델 (한국어 추가 학습 없이 그대로)

| ID | 모델 | 입력 | 상태 |
|---|---|---|---|
| G1 | [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) | 음성 최대 8초 | 한국어 지원, BSD-2, 약 8M 파라미터. **필수** |
| G2 | [LiveKit turn-detector 다국어](https://docs.livekit.io/agents/logic/turns/turn-detector) + 실시간 Whisper 전사 | 전사 텍스트 | 한국어 지원. 라이선스 확인 필요. **필수** |
| G3 | [Inworld SAVA](https://huggingface.co/inworld/sava) | 음성 | 오픈 웨이트, 25.5M. 한국어 지원은 문서로 확인되지 않아 **실험으로 확인** |
| G4 | [VoxTurn](https://huggingface.co/AustinXiao/voxturn) | 음성 (Qwen3-ASR-0.6B 기반) | 오픈 웨이트, eot-bench 상위권(제작자 발표). 라이선스 확인 필요 |
| G5 | 음성 입력 대형 모델(Qwen2.5-Omni 등)에 "말이 끝났나?" 질문 | 음성 | 느리므로 침묵 시점에만 호출. **추가 목표** |

상용 API(OpenAI Realtime 등)는 재현이 어렵고 비용이 들어 기본 범위에서 뺀다. 시간이 남으면 참고 행으로만 추가한다.

### 6.3 한국어 적응 모델 (우리 개선, 우선순위 순)

| ID | 방법 | 기대 효과 | 비용 |
|---|---|---|---|
| **K1** | Smart Turn v3.2를 Train-auto로 미세조정 (원래 데이터 일부 섞음) | 한국어 억양과 긴 멈춤에 적응 | 낮음 (공개 학습 코드, 작은 모델) |
| K2 | 한국어 문장 완결성 분류기: 작은 한국어 언어모델(예: klue/roberta-small)을 실시간 전사 입력으로 학습. 학습 데이터는 한국어 텍스트에서 자동 생성(완결 문장 = 끝, 중간에서 자른 문장 = 계속) | 문장 중간 멈춤 보호 | 낮음 (텍스트 학습 데이터를 무한히 만들 수 있음) |
| K3 | 결합: K1 점수 + K2 점수 + 침묵 길이 + 전사 신뢰도를 로지스틱 회귀로 합침. Train-auto로 학습, Think-Val로 확인 | 음향과 내용이 서로 보완 | 낮음 |
| K4 | 판단 규칙 개선: 침묵이 길어질수록 기준값 `θ`를 낮추는 규칙을 Think-Val로 맞춤 | 모델을 바꾸지 않고 규칙만으로 얻는 이득 측정 | 매우 낮음 |

### 6.4 비교 실험 설계

1. **일반 vs 적응:** G1과 K1을 비교한다. Think-Test와 Ext-ko에서 둘 다 좋아지면 일반화된 개선이고, Think-Test에서만 좋아지면 우리 데이터 분포에 과적합한 것이다.
2. **학습 데이터 출처별 효과:** K1을 T1만 / +T2 / +T3 / +T4로 학습해 비교한다. 특히 T4(음성 합성 데이터)가 실제 녹음 평가에서 도움이 되는지 본다.
3. **정보원별 효과:** 음향만(K1), 내용만(K2, R2), 결합(K3)의 유형별 FCR을 비교한다. 예상은 문장 중간 멈춤에서는 내용이 강하고, 문장 뒤 덧붙임에서는 음향이 강한 것이다.
4. **규칙만의 효과:** 같은 모델에 고정 `θ`를 쓴 경우와 K4를 비교한다.

**검증할 질문**
1. 일반 다국어 모델은 한국어의 생각 멈춤에서 침묵 규칙보다 나은가?
2. 자동 생성한 한국어 데이터로 미세조정하면 실제 녹음에서도 좋아지는가?
3. 문장 내용(전사)은 어떤 유형의 멈춤에서 도움이 되는가?

## 7. 홈페이지와 리더보드

- **GitHub Pages 정적 사이트:** About / Listen(직접 듣고 HOLD·END 맞히기) / Dataset / Evaluation / Baselines / Leaderboard / Submit / References.
- **리더보드:** `leaderboard.json` 하나로 그린다.
  - 표: 모델 그룹(R/G/K), Think-Test 대표 점수와 신뢰구간, Ext-ko 점수, Fixed, RTF
  - 상세: FCR-지연 곡선, 멈춤 길이별 생존율, 유형별 FCR
- **데이터 공개:** Hugging Face에 Think-Val과 Train-auto 생성 스크립트를 올린다. Think-Test는 비공개.
- **재현:** Colab 노트북 `01_prepare_data`, `02_baselines`, `03_train_k1`, `04_evaluate`.

## 8. 2일 일정과 역할

| 시점 | 사람(팀) | Claude / Codex |
|---|---|---|
| D1 오전 | 화자 배정, 녹음 시작 | 실시간 평가기 + 지표 + Ext-ko 불러오기 (Claude) |
| D1 오후 | 녹음 완료, Audacity 주석 | R1·G1·G2를 Ext-ko에서 실행하고 eot-bench 수치와 대조 (Claude) / Train-auto T2·T3 생성 스크립트 (Codex) / 홈페이지 뼈대 (Codex) |
| D1 밤 | Colab에서 K1 학습 실행 | T4 합성 데이터, K2 학습 데이터 생성 (Claude) |
| D2 오전 | Test 2차 확인, 일치도 계산 | Think-Val로 대표 점수 확정, R2·G3·G4·K2·K3·K4, 출처별 비교 실험 |
| D2 오후 | 결과 검토, 발표 문구 | Think-Test 공식 측정, 리더보드 반영, README·노트북 정리 |

**최소 제출본(꼭 지킬 선):** Think-Val/Test, 지침, 평가기, R1·G1·G2 결과(Think-Test + Ext-ko), K1, 리더보드 페이지.
**추가 목표:** G3~G5, K2~K4, 출처별 비교 실험, 상용 API 참고 행.

## 9. 라이선스와 윤리

- **녹음 동의:** 공개 범위와 철회 방법을 명시해 받는다.
- **외부 자료 라이선스:**
  - MINDS-14: CC BY 4.0
  - eot-bench-data: CC BY 4.0 / Apache-2.0으로 표기가 엇갈림. 확인 필요
  - Zeroth-Korean: 확인 필요
  - Smart Turn: BSD-2
  - LiveKit·VoxTurn·SAVA: 확인 필요
- **합성 데이터:** 음성 합성으로 만든 데이터는 데이터 카드에 "합성"이라고 명시한다.
- **개인정보:** 녹음 중 개인정보 발화를 금지한다. 개인정보가 들어간 파일은 제외한다.

## 10. 아직 정할 것

1. 녹음 화자 수와 Val/Test 배정 (3.1)
2. 대표 점수 Lat@5% / Lat@10%. Think-Val 결과를 보고 4.1 절차대로 정한다.
3. T4에 쓸 한국어 TTS 모델. D1에 후보 2~3개를 들어 보고 고른다.
4. 우리 데이터의 공개 라이선스: CC BY 4.0 또는 CC BY-NC 4.0
5. 제출 방식: GitHub 이슈 또는 구글 폼

## 참고자료

- [LiveKit eot-bench](https://github.com/livekit/eot-bench), [eot-bench-data](https://huggingface.co/datasets/livekit/eot-bench-data), [eot-bench 리더보드](https://livekit.com/benchmarks/eot-bench)
- [Smart Turn (pipecat-ai)](https://github.com/pipecat-ai/smart-turn), [smart-turn-v3 모델 카드](https://huggingface.co/pipecat-ai/smart-turn-v3)
- [LiveKit turn detector 문서](https://docs.livekit.io/agents/logic/turns/turn-detector)
- [Inworld SAVA](https://inworld.ai/blog/introducing-sava), [SAVA 모델 카드](https://huggingface.co/inworld/sava)
- [VoxTurn](https://huggingface.co/AustinXiao/voxturn)
- [TurnBench, IEEE SLT 2026](https://arxiv.org/abs/2608.25218)
- [TurnGPT, EMNLP Findings 2020](https://aclanthology.org/2020.findings-emnlp.268/), [Voice Activity Projection, Interspeech 2022](https://www.isca-archive.org/interspeech_2022/ekstedt22_interspeech.html)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [MINDS-14 (PolyAI)](https://huggingface.co/datasets/PolyAI/minds14), [Zeroth-Korean (OpenSLR 40)](https://www.openslr.org/40/)
