# 한국어 말차례 종료 판단 리더보드 v4 기획서

> **상태: 확정 초안 (2026-12-11).** 사용자 결정을 반영했다. "기본값" 표시는 사용자가 따로 정하지 않아 임시로 정한 값이고, 바꿀 수 있다. 확정되면 v3(`proposal_v3.md`)를 대체한다.

**한 줄 목표:** LiveKit [eot-bench](https://github.com/livekit/eot-bench)와 [블로그](https://livekit.com/blog/solving-end-of-turn-detection)의 방식을 거의 그대로 따라 한국어 리더보드를 만든다. frontier 모델(Gemini Live)을 직접 돌려 함께 비교하고, AI로 가공한 공개 자료로 Test 세트와 학습 데이터를 만든 뒤, Smart Turn v3.2를 미세조정해 **리더보드에서 성능이 오르는 것을 확인한다.**

## 0. 데이터 세 갈래

| 세트 | 자료 | 정답을 누가 만드나 | 언제 보나 | 무엇에 쓰나 |
|---|---|---|---|---|
| **Validation** | LiveKit eot-bench-data `ko` 377개 전체 | LiveKit 원 라벨 | 몇 번이고 봄 | 리더보드 주 표, 미세조정 체크포인트·판단 규칙 선택, 실패 유형 분석 |
| **Test** | Emilia-YODAS / YODAS2 한국어(CC BY 4.0) 자발화를 eot-bench 형식으로 가공 | **AI 전부** (사람 확인 없음, 한계로 명시) | **마지막에 한 번** | 선택이 끝난 모델의 일반화 확인 |
| **Train** | 공개 한국어 대화 텍스트(기본값: KLUE-WoS) → LLM이 쉼·필러·덧붙임을 넣은 대본 → 한국어 TTS | 대본의 쉼 위치 | 학습 내내 | Smart Turn 미세조정 |

- Validation과 Test는 데이터 성격이 아니라 **쓰는 방법**이 다르다. Validation 점수를 보고 체크포인트를 고르면 그 점수는 우리 모델에 조금 유리해진다. 그래서 고르는 데 한 번도 쓰지 않은 Test가 따로 있어야 "정말 나아졌다"고 말할 수 있다.
- 기준 모델(규칙·공개·상용)은 Validation으로 아무것도 고르지 않으므로, 이들 사이의 Validation 비교는 공정하다. **미세조정 효과는 Test 결과로 판단한다.**
- 세 세트의 출처가 모두 다르다(상담 에이전트 대화 / 유튜브 자발화 / TTS 합성). 학습과 평가가 겹칠 일이 없다.

## 1. v3와 달라지는 점

| 항목 | v3 | v4 |
|---|---|---|
| 평가 코드 | 자체 평가기(`evaluator/`) | **eot-bench fork** + 보고 항목 추가([eotbench_fork_plan.md](eotbench_fork_plan.md)). 점수 정의는 바꾸지 않음 |
| 모델 입력 | 오디오만 | eot-bench와 같음: 시점까지의 음성, 이전 대화, 0.5초 늦은 단어 전사 |
| eot-bench ko | 반으로 나눠 Ext-dev / Ext-test | 377개 전체를 **Validation** |
| 두 번째 평가 세트 | Synth-Diag (합성, 순위 제외) | **Test: AI로 가공한 실제 자발화** |
| 비교 모델 | 규칙, Smart Turn, K1 (+Gemini 참고) | eot-bench 어댑터의 공개·상용 모델 전부 + **Gemini Live** |
| 학습 데이터 | Zeroth 쉼 삽입, MINDS, TTS(선택) | **공개 대화 텍스트 → LLM 대본 → TTS** 만 |
| 사람 라벨 | 청취 검사 계획(실행 안 됨) | 이번 범위에는 없음. **사람이 AI와 대화한 녹음에 직접 라벨링한 Test는 향후 과제**(9장) |

## 2. 진행 순서

| 단계 | 할 일 | 결과물 |
|---|---|---|
| 1 | **eot-bench fork + 보고 항목 추가**: 신뢰구간, 짝지은 비교, 한국어 쉼 유형 태그, p90 지연, 0/1 모델의 실제 행동 점수 | fork 저장소, `extras.json` |
| 2 | **Validation 리더보드 1차**: 저장소에 이미 있는 한국어 예측 10여 개 모델로 표를 만들고, Gemini Live 어댑터를 fork에 옮겨 추가 | 리더보드 주 표 |
| 3 | **실패 유형 분석**: Validation에서 어떤 쉼(종결어미 뒤 덧붙임, 연결어미, 필러, 길이)을 끊는지 | 학습 데이터 설계 근거 |
| 4 | **학습 데이터 만들기**: 3단계 실패 유형을 겨냥한 LLM 대본 + TTS | `data/train_tts/` |
| 5 | **Smart Turn v3.2 미세조정**: 체크포인트는 Validation으로(규칙은 미리 정함, 5장). 미세조정 모델 어댑터를 fork에 추가 | 미세조정 모델 |
| 6 | **Test 만들기**: Emilia-YODAS/YODAS2 → AI 가공 → eot-bench 형식 | `data/test_ai/`, 데이터 카드 |
| 7 | **최종 채점**: 모든 모델을 Test에서 한 번 채점, 리더보드에 Validation과 나란히 | 최종 표, 홈페이지 |

- **6단계는 4~5단계와 함께 시작해도 된다.** 다만 Test의 출처와 가공 규칙은 **미세조정 결과를 보기 전에 고정**한다. 결과를 본 뒤 Test를 고치면 Test도 고르는 데 쓴 셈이 된다.

## 3. 평가 (eot-bench fork)

- **점수 정의:** eot-bench 그대로. 판단 규칙(기준값 × 최소 대기 × 최대 대기) 전체 탐색, hold 0.2~5초만 채점, `score_point`/`max` 점수 방식, 대표 지표(끊음 2·5·10%에서 최소 평균 지연, 지연 300·600ms에서 최소 끊음 비율).
- **대표 점수:** Lat@5%. LiveKit 블로그와 같은 보고 방식이다.
- **추가 보고:** fork 계획 3장(신뢰구간·짝지은 비교, 쉼 유형·길이별 생존율, p90 지연·말차례 단위 끊음, 0/1 모델 실제 행동).
- **자체 평가기(`evaluator/`):** fork의 추가 보고가 같은 값을 내는지 교차 확인하는 데만 쓰고, 확인이 끝나면 보관한다.

## 4. 비교 모델

| 그룹 | 모델 | Validation | Test |
|---|---|---|---|
| 규칙 | VAD 침묵 규칙 | eot-bench 결과 재사용 | 우리가 실행 |
| 공개 모델 | Smart Turn v3.2, LiveKit v1-mini, Inworld SAVA, VAP, UltraVAD, p99lab 등 | eot-bench 결과 재사용 | eot-bench 어댑터로 우리가 실행 (라이선스·실행 환경이 되는 것만) |
| 상용 | LiveKit v1(클라우드), OpenAI Realtime, Soniox, Deepgram Flux 등 | **eot-bench 결과 재사용(기본값)**: LiveKit이 이미 돌린 예측을 그대로 싣는다. 우리가 API를 부르지 않는다 | 실행하지 않음 (키·비용) |
| frontier | **Gemini Live** | 우리가 실행 (도구 있음, fork에 어댑터로 이식) | 우리가 실행 |
| 미세조정 | Smart Turn v3.2 + 한국어 TTS 학습 | 우리가 실행 | 우리가 실행 |

- 상용 모델은 측정 날짜와 모델 이름을 표에 적는다. 재사용한 결과는 "LiveKit 측정"으로 표시한다.
- Test는 CC BY 공개 자료이므로 Gemini API로 보내도 된다.

## 5. 미세조정 (Smart Turn v3.2)

- **코드:** `k1/`(ONNX → PyTorch 변환, 학습, ONNX 내보내기)를 그대로 쓴다.
- **망각 방지:** v3 1차 시도에서 합성만으로 학습하자 실제 음성의 단서를 잊었다. 이번에도 학습 데이터가 전부 TTS이므로 **원래 모델 출력으로 증류**(v3 2차 방식)를 유지한다.
- **확인할 것:** eot-bench의 Smart Turn 어댑터는 `score_point` 방식(구간마다 정해진 시점 하나의 점수)이다. 학습 표본을 뽑는 시점도 이 방식에 맞춘다.
- **체크포인트 규칙(미리 정함):** Validation Lat@5%가 가장 짧은 것. ±10ms 안에서 같으면 Lat@10%가 짧은 것. 학습 전 모델보다 나은 체크포인트가 없으면 "개선 없음"으로 보고한다. 평가한 체크포인트 수를 공개한다.
- **성공 기준(미리 정함):** Test에서 원래 Smart Turn보다 Lat@5%가 짧고, 짝지은 bootstrap에서 나을 확률이 95% 이상. Validation에서만 좋아지면 선택 효과로 보고한다.
- **추가 실험(시간이 되면):** 데이터 양 25·50·100%, 실패 유형별 대본 비율.

## 6. 학습 데이터 (공개 텍스트 → LLM → TTS)

1. **씨앗 텍스트:** 공개 한국어 과업 대화 텍스트. 기본값은 **KLUE-WoS**(식당·호텔·관광 예약 대화, CC BY-SA 4.0). 상담·예약 분야라 Validation과 비슷하다. 영어 OpenETD가 MultiWOZ로 한 방식과 같다.
2. **LLM 대본:** 사용자 발화를 골라 LLM이 쉼 표시를 넣고 말투를 바꾼다. 3단계 실패 유형을 겨냥한다. 비율은 실패 분석(`failure_analysis_v4.md` 4장)에 따라 **종결형 뒤 이어 말하기 40%, 숫자·철자 나눠 부르기 25%, 짧은 마무리 대답(eot) 20%, 연결어미·필러 뒤 쉼 15%**로 정했다.
   - 종결어미 뒤 덧붙임("예약할게요. [쉼] 아 그리고 두 명이요")
   - 연결어미 뒤 쉼, 필러("음…", "그…"), 자기 수정, 숫자·날짜·전화번호 나열, 짧은 대답("네", "아니요")
3. **TTS:** 여러 화자 목소리로 읽힌다. 쉼은 대본의 쉼 표시 위치에 넣고, 정답은 그 위치에서 정해진다(마지막 = eot, 나머지 = hold).
4. **흔적 없애기:** 쉼을 디지털 무음이 아닌 배경음으로 채우고, 음량·잡음을 무작위로 더한다. v3 생성기(`traindata/synth.py`)의 이 부분을 재사용한다.
5. **이전 대화:** WoS의 직전 시스템 발화를 `messages`로 함께 저장한다. 지금 Smart Turn은 쓰지 않지만 형식을 eot-bench와 맞춘다.

## 7. Test 세트 (공개 자발화 → AI 가공)

- **출처:** Emilia-YODAS 또는 YODAS2의 한국어(유튜브 자발화, CC BY 4.0). **가공한 Test를 재배포할 수 있다.**
- **가공(전부 AI):**
  1. 원 영상 단위 음성을 화자 분리(diarization)한다.
  2. 음성 인식으로 단어 시각을 얻는다.
  3. 같은 화자가 이어서 말한 구간을 한 말차례로 묶는다. 안의 쉼 = `hold`, 다른 화자가 말하기 전 마지막 쉼 = `eot`.
  4. 맞장구, 겹쳐 말하기, 음악·웃음 구간은 규칙으로 뺀다.
  5. 음성은 다른 화자가 시작하기 전까지 자른다.
- **표시:** 데이터 카드와 리더보드에 **"AI 라벨 Test (사람 확인 없음)"** 라고 쓴다.
- **한계:**
  - 화자 분리와 음성 인식의 오류가 정답에 그대로 들어간다.
  - 정답이 "누가 다음에 말했나"로 정해지므로, 끊음 판단 모델의 판단이 정답이 되는 문제는 상대적으로 작다.
  - 사람끼리의 유튜브 대화라서 상담 에이전트 대화(Validation)와 분야가 다르다.
- **규모(기본값):** 약 400 말차례. Validation(377)과 비슷하게 맞춘다.
- **확인 결과:** Emilia-YODAS는 접근 승인이 필요한(gated) 데이터라 원 영상 음성이 있는 **YODAS2(`espnet/yodas2.1`, ko000)** 를 썼다.
- **실제로 만든 방법** (`tools/build_test_yodas.py`):
  1. 자막에서 질문·짧은 대답 비율이 높은 영상을 골라(뉴스·광고·음악 제외) 원 영상 음성만 받는다(203개 영상).
  2. 화자 분리: Silero VAD로 말소리 구간을 찾고, 구간마다 wespeaker 목소리 임베딩을 뽑아 코사인 거리로 묶는다.
     pyannote 3.1은 접근 승인 전이라 쓰지 못했다. 말차례가 바뀌는 곳은 항상 0.3초 이상 쉰 곳이라 VAD 구간 단위 화자 라벨로 충분하다.
     한 영상에서 20초 미만인 화자는 같은 목소리가 갈라진 경우가 많아 뺀다.
  3. 한 화자의 연속 구간 = 한 말차례. 안의 쉼 = `hold`(0.1초 격자), 다른 화자 직전 쉼 = `eot`(0.3초 이상, 조용해야 함).
     음성은 다음 화자 20 ms 전까지 자르고, 그 영상의 배경음을 이어 붙여 eot를 1.5~3초로 늘린다.
  4. Whisper large-v3-turbo로 단어 시각과 앞 화자의 말(`messages`)을 얻는다. 같은 말이 반복되는 전사, eot 안에 단어가 있는 전사는 뺀다.
  5. Gemini가 A의 말과 B의 첫마디를 읽고 `complete` / `cut_in`(A가 문장 중간) / `unusable`(음악·의미 없는 전사)로 판정해 `complete`만 남긴다.
  6. 영상당 최대 10개, 약 400개를 뽑아 eot-bench 형식(`test` split)으로 `gimghoon/ko-eot-bench-test`에 올린다.

## 8. 리더보드 구성

| 열 | 내용 |
|---|---|
| Validation Lat@5% [95% CI] | **주 순위.** LiveKit 공식 한국어 수치와 같다 |
| Test Lat@5% [95% CI] | AI 라벨 Test. 미세조정 효과는 이 열로 판단한다 |
| Lat@2/10%, FCR@300/600ms | 두 세트 모두 |
| 실제 행동 | 0/1 모델의 규칙 탐색 없는 끊음 비율·지연 |
| 쉼 유형별 끊음 비율 | 종결어미 / 연결어미 / 필러 |
| 종류, 측정 주체, 날짜 | 규칙·공개·상용·frontier·미세조정 / LiveKit·우리 |

## 9. 향후 과제: 사람이 만든 Test

- 사람이 실제로 AI 음성 에이전트와 대화하는 과정을 녹음한다. eot-bench와 같은 "사람 ↔ 에이전트" 조건이다.
- 사람이 직접 hold/eot 라벨을 단다.
- 이 세트로 AI 라벨 Test의 결과가 맞는지 다시 확인한다.
- 이번 범위에서는 녹음하지 않는다. v3의 녹음 지시문과 주석 도구는 이때 참고하도록 보관한다.

## 10. 기존 자산 처리

| 자산 | 처리 |
|---|---|
| `evaluator/`, `tests/test_metrics.py` | fork 교차 확인 뒤 `archive/` |
| `baselines/vad_silence.py`, `smart_turn.py` | 보관 (eot-bench 어댑터로 대체) |
| `tools/gemini_live_eot.py`, `docs/gemini_live.md` | **유지**, fork 어댑터로 이식 |
| `k1/` | **유지**, 미세조정에 사용 |
| `traindata/synth.py`(배경음·음량 처리) | **유지**, TTS 데이터 후처리에 재사용 |
| `traindata/make_train_auto.py`, `align_words.py`, MINDS·Zeroth 관련 | 보관 |
| `traindata/make_tts_turns.py`, `tts_scripts.json` | 새 LLM 대본 + TTS 생성기의 출발점으로 수정 |
| Synth-Diag (`data/synth_diag`, Hugging Face, 카드) | 리더보드에서 빼고 보관. Hugging Face 공개본은 그대로 둔다 |
| `tools/fetch_ext_ko.py`, `split_ext_ko.py`, `data/ext_ko/` | 보관 (eot-bench가 데이터를 직접 받음) |
| `reports/`, `scores/` (v3 결과) | `archive/v3/` |
| `baselines/k1_smart_turn.py` (v3 K1) | 보관 |
| 녹음 관련(`recording_protocol.md`, `data/prompts.csv`, 템플릿, `prepare_audio.py`, `build_annotations.py`, 지침 B부) | 9장 향후 과제용으로 `archive/` |
| `docs/proposal_v2.md`, `proposal_v3.md`, `design_review.md` | `docs/archive/` |
| `docs/related_work.md` | 유지, v4 기준으로 시사점 갱신 |
| `docs/annotation_guideline.md` | **새로 씀**: Validation 라벨 정의, Test AI 가공 규칙, 학습 데이터 생성 규칙 |
| `site/` | 유지, fork 출력을 읽도록 수정 |
| `notebooks/03`, `04` | 새 흐름에 맞게 다시 씀 |
| `README.md`, `docs/presentation_notes.md` | v4 확정 뒤 다시 씀 |

## 11. 위험과 대책

| 위험 | 대책 |
|---|---|
| TTS로만 학습하면 실제 음성에서 나빠짐 | 증류 유지, Validation으로 확인. 개선이 없어도 그대로 보고 |
| AI 라벨 Test의 오류 | "사람 확인 없음"을 명시, 9장 사람 Test로 나중에 검증 |
| Emilia-YODAS에서 대화 순서 복원이 안 됨 | YODAS2 원 음성으로 다시 가공 |
| TTS·LLM 라이선스 | 공식 저장소에서 확인 후 사용, 데이터 카드에 기록 |
| eot-bench 원 저장소 갱신 | 추가 코드는 새 모듈 하나(`extras.py`)로 분리 |

## 12. 결정 기록

| 날짜 | 결정 |
|---|---|
| 2026-12-11 | eot-bench ko 377개 = Validation (분할 없음) |
| 2026-12-11 | 평가 코드 = eot-bench fork + 보고 항목 추가 (`eotbench_fork_plan.md`) |
| 2026-12-11 | Test = Emilia-YODAS/YODAS2 한국어, 정답은 전부 AI, 한계로 명시 |
| 2026-12-11 | 학습 데이터 = 공개 대화 텍스트 → LLM 대본 → TTS |
| 2026-12-11 | 미세조정 = Smart Turn v3.2 |
| 2026-12-11 | 직접 돌리는 frontier = Gemini Live |
| 2026-12-11 | 사람 녹음·라벨 Test = 향후 과제 |
| 2026-12-11 | 학습 음성 TTS = Qwen3-TTS 기본 모델(Apache-2.0, 참고 음성으로 목소리 복제), 대본 LLM = Gemini API |
| 2026-12-11 | 학습 대본 비율 = 종결형 뒤 이어 말하기 40%, 숫자·철자 25%, 짧은 마무리 eot 20%, 연결어미·필러 15% (`failure_analysis_v4.md`) |
| 2026-12-11 | Test 원천 = YODAS2(Emilia-YODAS는 gated). 화자 분리 = Silero VAD + wespeaker 임베딩 군집(pyannote 3.1 접근 승인 전) |
| 2026-12-11 | 미세조정 체크포인트 = lr 2e-5, 증류 0.3, 3 epoch 중 Validation Lat@5%가 가장 짧은 step (세 설정 중) |
| 2026-12-11 | Test 결과를 그대로 공개(모든 모델이 VAD 기준선 수준이라는 발견으로 보고) |
| 2026-12-11 | 체크포인트 규칙대로 고른 step 690을 함께 공개·채점(공개 기본 파일 step 345는 그대로 둠) |

**기본값으로 둔 것(바꿀 수 있음):** 씨앗 텍스트 KLUE-WoS, Test 약 400개, 상용 모델 Validation 결과는 LiveKit 측정 재사용, 새 마감일 미정.

## 13. 결과 (2026-12-11)

**미세조정 학습:** 대본 1,465개(Gemini, KLUE-WoS 씨앗) × 목소리 2개를 Qwen3-TTS로 합성해 Whisper 검사를 통과한 2,469개 중
학습 2,268개(나머지는 dev 대본·화자). 세 설정(lr 1e-5/증류 0.5, lr 2e-5/증류 0.3, lr 2e-5/증류 0)을 3 epoch씩 돌려
Validation Lat@5%가 가장 짧은 lr 2e-5/증류 0.3의 step 345를 골랐다(L4에서 설정당 약 4분).

**Test:** YODAS2 ko000 자막 391개 조각에서 대화형 영상을 골라 203개 영상을 받았다. 화자가 둘 이상인 83개 영상에서
후보 921개 → 영상당 10개까지 673개 전사 → Gemini 판정에서 104개, 전사 검사에서 51개를 빼고 518개 → 영상당 10개, 400개.

| 모델 | Validation Lat@5% | Test Lat@5% | Test AUC |
|---|---|---|---|
| Smart Turn v3.2 | 734 ms | 2,356 ms | 0.589 |
| Smart Turn KO v4 (미세조정) | 691 ms | 2,170 ms | 0.569 |
| LiveKit v1.1-mini | 410 ms | 2,148 ms | 0.580 |
| Gemini Live | 939 ms | 2,500 ms | – |
| VAD 기준선 | 900 ms | 2,500 ms | – |

- **미세조정 판정:** KO v4가 Smart Turn보다 앞설 확률은 Validation 96.9%(체크포인트 선택에 써서 낙관적), Test 75.9%.
  미리 정한 기준(Test에서 95% 이상)에 못 미쳐 **개선으로 보지 않는다.**
- **Test에서는 모든 모델이 VAD 기준선과 거의 같다.** 원인을 확인한 것:
  - 쉼 구간 배경음이 조용한 말차례만 남겨도(신호 대 잡음 20·25·30 dB 이상) AUC가 오르지 않았다.
  - 화자 분리 오류를 의심해 eot 앞뒤 목소리 임베딩이 확실히 다른 말차례만 남겨도(코사인 유사도 < 0.2) AUC는 0.55 이하였다.
  - 텍스트만 보는 LiveKit mini도 같은 수준(0.58)이었다.
  - 따라서 정답 자체가 국소 단서로 구분하기 어려운 것으로 본다. 유튜브 일상 대화에서는 완결된 문장 뒤에 쉬고 이어 말하는 hold가 많아
    말차례 끝과 구분되지 않는다(상담 통화인 Validation의 hold는 주로 문장 중간). Smart Turn이 hold를 "끝남"으로 보는 비율은
    Test 45%, Validation 24%이고, eot를 "끝남"으로 보는 비율은 Test 56%, Validation 80%다.
- **체크포인트 규칙을 지키지 못한 점과 바로잡은 것:** 5장 규칙은 "Lat@5% 최솟값, ±10ms 안이면 Lat@10%가 짧은 것"인데 학습 코드가
  최솟값만 골라 step 345를 공개했다. 같은 설정의 step 690은 Lat@5% 700ms(9.6ms 차이), Lat@10% 486ms(step 345는 534ms)라 규칙대로면 step 690이다.
  step 690을 HF에 별도 파일(`smart-turn-ko-v4-step690.onnx`)로 올려 같은 방식으로 채점했다.

  | | Validation Lat@5% | Validation Lat@10% | Test Lat@5% | Test AUC | Smart Turn보다 나을 확률 (Val / Test) |
  |---|---|---|---|---|---|
  | step 345 (공개 기본) | 691ms | 534ms | 2,170ms | 0.569 | 96.9% / 75.9% |
  | **step 690 (규칙대로)** | 700ms | 486ms | 2,292ms | 0.575 | 99.3% / 76.4% |

  두 체크포인트끼리는 차이가 없다(step 690이 나을 확률 Validation 62.9%, Test 42.2%). **어느 쪽이든 Test 기준에 못 미쳐 결론은 같다.**
- **결론:** 이 Test는 "분야가 바뀌면 모든 모델이 크게 무너진다"는 것을 보여 주지만, 모델 사이의 차이나 미세조정 효과를 가려내지는 못한다.
  사람이 녹음·라벨링한 Test(9장)가 여전히 필요하다.
- **직접 돌리지 못한 것:** LiveKit v1.1은 LiveKit 클라우드 키가 필요해 Test 결과가 없다. 상용 모델은 Validation(LiveKit 측정)만 있다.
