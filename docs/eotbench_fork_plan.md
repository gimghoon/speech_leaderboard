# eot-bench fork 계획: 한국어 평가를 위한 보고 항목 추가

2026-12-11 작성. LiveKit [eot-bench](https://github.com/livekit/eot-bench)(Apache-2.0)를 fork한다. **점수 정의는 하나도 바꾸지 않고**, 한국어 평가에 필요한 보고 항목 네 가지만 더한다. LiveKit 공식 수치와 비교할 수 있는 상태를 유지하면서, 차이의 확실성과 실패 원인을 볼 수 있게 하는 것이 목표다.

## 1. 왜 fork하나

- **모델을 같은 조건으로 돌릴 수 있다.** 베이스라인은 eot-bench와 같은 모델을 같은 입력 규칙으로 돌려야 비교가 된다. 그 규칙은 시점까지의 음성, 이전 대화, 0.5초 늦은 단어 전사다. eot-bench에는 이미 어댑터가 있다: Smart Turn, LiveKit v1.1과 v1-mini, Inworld SAVA, VAP, UltraVAD, p99lab, OpenAI Realtime, Soniox, Deepgram Flux, Gradium, Cartesia 등.
- **한국어 예측 결과가 이미 저장소에 있다.** `output/livekit__eot-bench-data__validation__min_silence_100ms/ko/`에 모델 10여 개의 `predictions.parquet`(시점별 확률)가 들어 있다. 추가할 지표는 이 파일만으로 계산되므로 모델을 다시 돌리지 않아도 된다.
- **우리 평가기의 강점을 옮겨 붙인다.** `speechend/evaluator/metrics.py`의 신뢰구간과 분석 코드는 같은 정의 위에서 동작하므로 옮기기 쉽다.

## 2. eot-bench 구조 (fork 전 확인한 것)

| 항목 | 내용 |
|---|---|
| 데이터 스키마 | 필수 `id`, `language`, `audio`, `silence_spans` / 선택 `messages`, `words`, `cohort` |
| 예측 파일 | `predictions.parquet`: `id`, `language`, `span_index`, `timestamp`, `silence_dur`, `p_eot`, `label` (침묵 구간마다 0.1초 간격) |
| 채점 | `eot_harness/metrics.py`. 기준값 × 최소 대기 × 최대 대기를 모두 탐색해 끊음 비율과 평균 지연을 계산 |
| 점수 방식 2가지 | `score_point`: 구간마다 정해진 시점(예: 0.2초)의 점수 하나만 씀 (Smart Turn 등 일괄 어댑터) / `max`: 시점별 점수 전체를 씀 (스트리밍 어댑터) |
| hold 필터 | 0.2~5.0초 hold만 채점, eot는 전부 |
| 대표 지표 | 끊음 2·5·10% 예산에서 가장 짧은 평균 지연, 지연 300·600ms에서 가장 낮은 끊음 비율 |
| 명령 | `predict`, `predict-streaming`, `compute-metrics`, `compare-models`, `compare-languages` |

## 3. 추가할 것

### 3.1 신뢰구간과 짝지은 비교

- **방법:** 말차례(`id`) 단위 bootstrap 1,000회. 매 회 말차례를 복원 추출한 가중치로 모든 판단 규칙의 끊음 비율과 평균 지연을 다시 계산하고, 대표 지표를 다시 뽑는다.
- **출력:** 대표 지표마다 95% 신뢰구간, 그리고 예산을 만족하는 규칙이 없는 회차의 비율.
- **짝지은 비교:** 두 모델에 **같은 재표본**을 적용해 "A가 B보다 나을 확률"을 낸다. 95% 미만이면 "차이 불확실"로 표시한다.
- **왜 필요한가:** 한국어는 377개, 채점 hold는 약 380개다. 끊음 5% 기준이면 hold 19개 정도가 점수를 정한다. 지금 리더보드의 수십 ms 차이가 의미 있는지 알 수 없다.

### 3.2 한국어 쉼 유형과 쉼 길이 분석

- **쉼 유형 태그:** 데이터의 `words`(단어 시각)를 보고, hold 직전 어절로 자동 분류한다.

| 태그 | 직전 어절 예 | 의미 |
|---|---|---|
| `final_ending` (종결어미) | …다, …요, …니다, …죠, …까 | 문장이 끝난 듯 들리지만 말을 덧붙임. 가장 끊기 쉬움 |
| `connective_ending` (연결어미) | …는데, …고, …서, …면, …지만, …니까 | 이어질 것이 분명함 |
| `filler` (필러) | 음, 어, 그, 저, 뭐, 아 | 머뭇거림 |
| `other` | 그 밖 | 명사·조사로 끝남 등 |

  - 태그는 별도 파일(`tags.parquet`: `id`, `span_index`, `tag`)로 만들어 데이터와 분리한다. 자동 규칙이므로 무작위 표본 일부를 사람이 확인하고 일치율을 보고한다.
- **보고:** 대표 운영점(Lat@5% 규칙)에서 다음을 계산한다.
  - 태그별 끊음 비율
  - 쉼 길이 구간별 생존율(끊지 않고 기다린 비율): 0.2~0.5 / 0.5~1 / 1~2 / 2~5초
  - 각 구간의 표본 수. 1초 이상 hold는 18개뿐이라 함께 적는다.

### 3.3 p90 지연과 말차례 단위 끊음 비율

- **p90 지연:** 평균은 가끔 아주 늦게 응답하는 경우를 가린다.
- **말차례 단위 끊음 비율:** 한 말차례에서 한 번이라도 끊은 비율. 사용자 체감에 더 가깝다.
- 둘 다 대표 운영점에서 계산하고, 신뢰구간도 3.1과 같은 재표본으로 낸다.

### 3.4 0/1 판단 모델의 "실제 행동" 점수

- **문제:** OpenAI Realtime, Soniox, Cartesia 같은 상용 API는 확률 없이 0/1만 준다. 그래서 판단 규칙 탐색은 사실상 "최소 대기를 얼마나 길게 잡느냐"만 고르는 셈이 된다.
- **추가:** 규칙 탐색 없이 모델이 처음 1을 낸 시각을 그대로 응답 시점으로 보고 다음을 보고한다.
  - hold 끊음 비율
  - eot 평균·p90 지연
  - eot에서 끝까지 응답하지 않은 비율
- **주의:** 한국어 데이터는 eot 뒤 음성이 짧다(중앙값 약 1.1초, 377개 중 163개가 1초 미만). 음성이 끝날 때까지 응답이 없으면 "응답 없음"으로 따로 센다. 이 한계는 보고서에 적는다.

## 4. 구현 방식

- **새 모듈 하나로 분리:** `eot_harness/extras.py`. 기존 파일은 고치지 않는다. 그래야 LiveKit이 원 저장소를 갱신해도 쉽게 따라갈 수 있다.
- **새 명령 하나:**
  ```bash
  python -m eot_harness extras <span_set_dir> --tags tags.parquet --n-boot 1000 --pairs
  ```
  span-set 폴더 안 모델별 `predictions.parquet`와 `manifest.json`(`score_point`)을 읽어 `extras.json`과 `extras_report.md`를 쓴다.
- **채점 일치 확인:** extras가 bootstrap 없이 계산한 대표 지표가 원래 `summary.json` 값과 같은지 테스트로 확인한다. `score_point`와 `max` 두 방식을 모두 확인한다. 정의를 바꾸지 않았다는 증거다.
- **태그 스크립트:** `scripts/tag_ko_pauses.py`. 데이터의 `words`로 3.2 태그를 만든다.
- **테스트:** `tests/test_extras.py`. 작은 가짜 예측으로 신뢰구간, 짝지은 비교, 태그별 집계, 0/1 행동 점수를 확인한다.

## 5. 순서

1. GitHub에서 eot-bench를 fork하고 로컬에 받는다. 저장소에 함께 실린 `output/` 한국어 결과를 쓴다.
2. 가벼운 실행 환경을 만든다. 채점에는 `numpy<2`, `pandas`, `pyarrow`, `pytest`만 필요하고, 모델 실행용 의존성은 나중에 필요할 때 설치한다.
3. `extras.py`를 구현한다: 3.1 → 3.3 → 3.4 → 3.2 순서. 태그가 필요한 3.2가 가장 손이 많이 간다.
4. 한국어 결과로 일치 확인 테스트를 하고, 모델 10여 개의 extras 표를 만든다.
5. 결과를 우리 리더보드(`speechend/site`)에 연결한다.
6. 이후 Gemini Live 어댑터(`tools/gemini_live_eot.py` 이식)와 미세조정 모델 어댑터를 같은 fork에 추가하고, 새 test 세트도 eot-bench 형식으로 만들어 같은 명령으로 채점한다.

## 6. 바꾸지 않는 것

- 판단 규칙 격자, hold 0.2~5초 필터, 대표 지표 선택 방식, `score_point`·`max` 점수 방식
- 기존 명령과 출력 파일(`summary.json`, `tradeoff.parquet`, `report.md`)

이 범위를 지키면 우리 리더보드의 기본 수치는 LiveKit 공식 한국어 수치와 그대로 같다. 추가한 항목은 그 옆에 붙는 보조 정보다.
