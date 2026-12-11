# 한국어 말차례 종료 판단 리더보드

김지훈 · 202220760

- 리더보드 사이트: <https://gimghoon.github.io/speech_leaderboard/>
- 기획서: [docs/proposal_v4.md](docs/proposal_v4.md) (13장 결과) · 정답 작성 지침: [docs/annotation_guideline.md](docs/annotation_guideline.md) · 관련 연구: [docs/related_work.md](docs/related_work.md)
- 평가 코드: [eot-bench fork `ko-extras`](https://github.com/gimghoon/eot-bench/tree/ko-extras) (LiveKit eot-bench + 신뢰구간·짝지은 비교·쉼 유형 보고, 한국어 결과 전부)
- Test 데이터셋: [gimghoon/ko-eot-bench-test](https://huggingface.co/datasets/gimghoon/ko-eot-bench-test) (AI 라벨 400개, CC BY 4.0)
- 미세조정 모델: [gimghoon/smart-turn-ko-v4](https://huggingface.co/gimghoon/smart-turn-ko-v4) (BSD-2) · 학습 대본: [data/train_tts](data/train_tts/README.md) (CC BY-SA 4.0)
- 재현 노트북(Colab): [04_evaluate](https://colab.research.google.com/github/gimghoon/speech_leaderboard/blob/main/notebooks/04_evaluate.ipynb) (채점) · [03_train_k1](https://colab.research.google.com/github/gimghoon/speech_leaderboard/blob/main/notebooks/03_train_k1.ipynb) (학습 데이터와 미세조정)
- 이전 버전: v3(12월 9일, Ext 분할·Synth-Diag) 문서는 [docs/archive](docs/archive), 결과는 [archive/v3](archive/v3) · 파일럿(10월 29일)은 태그 [`v1-pilot`](https://github.com/gimghoon/speech_leaderboard/tree/v1-pilot)

음성 AI는 사용자가 조용해지면 응답할지 정해야 합니다. 생각하느라 멈춘 사람은 **기다리고(hold)**, 말을 끝낸 사람에게는 **빨리 응답(eot)** 해야 합니다. 이 리더보드는 LiveKit [eot-bench](https://github.com/livekit/eot-bench)의 정의와 평가 코드를 그대로 써서 한국어 모델을 비교합니다.

## 데이터 세 갈래

| 세트 | 출처 | 규모 | 정답 | 용도 |
|---|---|---|---|---|
| **Validation** | LiveKit eot-bench-data `ko` 전체 (상담 에이전트와 통화하는 사용자) | 377개, hold 382 | 원 라벨 그대로 | **주 순위**, 체크포인트 선택 |
| **Test** | YODAS2 한국어 유튜브 대화 → 화자 분리·Whisper·Gemini로 가공 | 400개, hold 245 (82개 영상) | **AI 라벨(사람 확인 없음)** | 미세조정 효과 판단, 한 번만 |
| Train | KLUE-WoS 대화 → Gemini 대본 1,465개 → Qwen3-TTS | 2,268개 | 대본의 쉼 위치 | Smart Turn 미세조정 |

세 세트는 출처가 모두 다릅니다. Test 가공 규칙은 미세조정 결과를 보기 전에 정했고, 결과를 본 뒤 바꾸지 않았습니다. 정답 규칙은 [정답 작성 지침](docs/annotation_guideline.md) A부에 있습니다.

## 결과 (대표 점수 Lat@5%: 끊음 비율 5% 이하에서 가장 짧은 평균 응답 지연, ms)

**Validation** (eot-bench ko 377개). "LiveKit"은 LiveKit이 공개한 예측, "우리"는 직접 실행.

| # | 모델 | 종류 | Lat@5% [95% CI] | Lat@10% | 측정 |
|---|---|---|---|---|---|
| 1 | LiveKit Turn Detector v1.1 | 클라우드 | 324 [245, 402] | 234 | LiveKit |
| 2 | LiveKit v1.1-mini | 공개 | 410 [317, 578] | 285 | LiveKit |
| 3 | **Smart Turn KO v4 (step 345)** | 미세조정 | **691 [607, 791]** | 534 | 우리 |
| 4 | Smart Turn KO v4 step 690 (규칙대로) | 미세조정 | 700 [556, 776] | 486 | 우리 |
| 5 | Inworld SAVA | 공개 | 710 | 572 | LiveKit |
| 6 | ultraVAD | 공개 | 731 | 636 | LiveKit |
| 7 | Smart Turn v3.2 | 공개 | 734 [645, 825] | 586 | LiveKit |
| 8 | Soniox | 상용 STT | 786 | 615 | LiveKit |
| 9 | VAP | 공개 | 800 | 642 | LiveKit |
| 10 | OpenAI GPT Realtime 2 | frontier | 824 | 668 | LiveKit |
| 11 | Gradium | 상용 STT | 830 | 685 | LiveKit |
| 12 | VAD 침묵 규칙 | 규칙 | 900 [800, 1500] | 700 | 평가기 |
| 13 | Gemini Live | frontier | 939 | 939 | 우리 |

**Test** (AI 라벨 400개, 직접 돌린 모델만)

<!-- TEST_TABLE -->
| 모델 | 판단 방식 | Lat@5% [95% CI] | Lat@10% |
|---|---|---|---|
| **Inworld SAVA** | 스트리밍(쉼 동안 계속) | **1900 [1536, 2356]** | 1394 |
| VAP | 스트리밍(쉼 동안 계속) | 2091 [1721, 2280] | 1448 |
| LiveKit v1.1-mini | 전사(텍스트) | 2148 [1707, 2500] | 1482 |
| Smart Turn KO v4 (step 345) | 쉼 0.2초 시점 하나 | 2170 [1652, 2428] | 1459 |
| Smart Turn KO v4 step 690 | 쉼 0.2초 시점 하나 | 2292 [1695, 2500] | 1454 |
| Smart Turn v3.2 | 쉼 0.2초 시점 하나 | 2356 [1701, 2500] | 1456 |
| Gemini Live | 0/1 이벤트 | 2500 | 1500 |
| VAD 침묵 규칙 | 침묵 길이 | 2500 [2000, 2500] | 1500 |
<!-- /TEST_TABLE -->

- **미세조정:** Validation에서 734 → 691 ms(짝지은 bootstrap에서 앞설 확률 96.9%, 이 세트로 체크포인트를 골라 낙관적). Test에서는 앞설 확률 75.9%로, **미리 정한 기준(95%)에 못 미쳐 개선으로 보지 않습니다.** 미리 정한 체크포인트 규칙대로 고른 step 690도 Test 76.4%로 같습니다.
- **Test에서는 모든 모델이 크게 느려집니다.** 쉼 0.2초 시점 하나로 판단하는 모델은 침묵 규칙 근처로 떨어지고, 쉼 동안 계속 판단을 고치는 **Inworld SAVA가 가장 잘 버팁니다**(Smart Turn보다 앞설 확률 96.9%). 일상 대화에서는 완결된 문장 뒤에 쉬었다가 이어 말하는 일이 많아 쉼 직후의 소리만으로는 말차례 끝과 구분되지 않습니다. 배경음·화자 분리 오류, 늘인 eot의 배경음이 원인이 아님을 확인했습니다(기획서 13장).
- **데이터 양·대본 유형 실험:** 학습 데이터를 25%만 쓰거나 대본 유형 하나를 빼도 Validation Lat@5%가 686~712 ms로 구분되지 않습니다(기획서 13장).
- ultraVAD는 실행 환경 메모리가 부족해, LiveKit v1.1은 클라우드 키가 필요해 Test 결과가 없습니다.
- 전체 지표(Lat@2/10%, 끊음@300/600ms, p90, 쉼 유형별 끊음)는 [site/leaderboard.md](site/leaderboard.md)와 사이트에 있습니다.

## 재현

### 1. 채점 (eot-bench fork)

```bash
git clone -b ko-extras https://github.com/gimghoon/eot-bench && cd eot-bench
uv venv && uv pip install -e .
# Validation: 모델 하나 실행 → 지표
eot-harness predict --path livekit/eot-bench-data --name ko --split validation \
  --adapter eot_harness.smart_turn_ko_adapter:SmartTurnKoAdapter --batch-size 64 --output-dir output
# Test: 직접 돌릴 수 있는 모델 전부 + 지표 + 쉼 태그 + 신뢰구간·짝지은 비교
bash scripts/run_ko_test.sh
```

결과는 `output/<데이터>__<split>__min_silence_100ms/ko/` 아래 모델별 폴더와 `extras/extras.json`에 생깁니다. 저장된 결과가 fork에 모두 있어서, 다시 실행하지 않고 바로 사이트 데이터를 만들 수 있습니다.

### 2. Test 만들기 (`tools/build_test_yodas.py`)

```bash
pip install -r requirements.txt
python tools/build_test_yodas.py --work work/test_v4 --stages select,fetch            # 영상 고르기, 원 음성 받기
python tools/build_test_yodas.py --work work/test_v4 --stages diarize,turns --diarizer vad-embed
python tools/build_test_yodas.py --work work/test_v4 --stages words --per-video 10    # Whisper (GPU/MPS 권장)
GEMINI_API_KEY=... python tools/build_test_yodas.py --work work/test_v4 --stages check,export --per-video 10
```

### 3. 학습 데이터와 미세조정

```bash
GEMINI_API_KEY=... python -m traindata.make_llm_scripts --n 1500 --out data/train_tts/scripts.jsonl   # 공개본이 이미 있음
python -m traindata.make_tts_v4 --scripts data/train_tts/scripts.jsonl \
    --zeroth data/sources/zeroth_train --out <drive>/train_tts --qc            # Colab GPU, Qwen3-TTS + Whisper 검사
python tools/fetch_ext_ko.py data/ext_ko                                       # Validation 음성 (체크포인트 선택용)
python -m k1.train --train <drive>/train_tts/turns.jsonl --split train --scripts data/train_tts/scripts.jsonl \
    --select data/ext_ko/annotations.jsonl --select-mode score_point --taus 0.1,0.2,0.3 \
    --lr 2e-5 --distill 0.3 --epochs 3 --evals-per-epoch 4 --out runs/v4_d03_lr2e5
python -m k1.export runs/v4_d03_lr2e5/ckpt_690.pt smart-turn-ko-v4-step690.onnx  # 특정 체크포인트 내보내기
```

합성 음성은 실제 사람(Zeroth-Korean 화자)의 목소리를 복제한 것이라 공개하지 않습니다. 대본과 코드로 다시 만들 수 있습니다. 전체 흐름은 노트북 `03_train_k1.ipynb`에 있습니다.

### 4. 사이트

```bash
python tools/build_site_data.py --validation <fork>/output/livekit__eot-bench-data__validation__min_silence_100ms/ko \
    --test <fork>/output/gimghoon__ko-eot-bench-test__test__min_silence_100ms/ko --out site/leaderboard.json
python -m http.server 8765 --directory site      # 로컬 미리보기
```

`main`에 `site/` 변경을 push하면 GitHub Actions(`.github/workflows/pages.yml`)가 GitHub Pages로 배포합니다.

## 모델 추가하기

eot-bench 어댑터 형식(`predict_batch` 또는 스트리밍 `predict_turn`)으로 모델을 감싸면 위 명령으로 Validation과 Test를 채점할 수 있습니다. 가장 짧은 예는 fork의 `eot_harness/smart_turn_ko_adapter.py`(ONNX 파일 하나를 바꿔 끼움)입니다. 결과 폴더를 `tools/build_site_data.py`로 모으면 사이트에 반영됩니다.

## 폴더

```
docs/proposal_v4.md            기획서 (현재). 13장 결과, 12장 결정 기록
docs/annotation_guideline.md   정답 작성 지침: A부 세 세트의 정답 / B부 사람 녹음 Test(향후)
docs/failure_analysis_v4.md    Validation에서 Smart Turn이 끊는 쉼 유형
docs/eotbench_fork_plan.md     fork에 더한 보고 항목
docs/presentation_notes.md     발표 노트
docs/gemini_live.md            Gemini Live 측정 방법
tools/build_test_yodas.py      Test 가공 전체
tools/build_site_data.py       fork 결과 → site/leaderboard.json
tools/failure_analysis.py      실패 유형 분석
tools/fetch_ext_ko.py          eot-bench ko 내려받기 (학습 중 Validation 채점용)
traindata/make_llm_scripts.py  Gemini 대본 생성
traindata/make_tts_v4.py       Qwen3-TTS 합성, 쉼 넣기, Whisper 검사 (synth.py의 배경음 처리 재사용)
data/train_tts/                학습 대본 1,465개와 카드
k1/                            Smart Turn PyTorch 복원(model.py), 학습(train.py), ONNX 내보내기(export.py)
evaluator/                     v3 자체 평가기. k1/train.py의 Validation 채점에 사용 (fork와 같은 값 확인)
site/                          홈페이지 (leaderboard.json을 읽어 그림)
licenses/                      외부 자료 출처와 이용 조건
archive/v3/                    v3 기준 모델·점수·합성 생성기
archive/recording/             사람 녹음 Test(향후 과제)용 지시문·도구·서식
docs/archive/                  v2·v3 기획서, 설계 검토, v3 발표 노트
```

## 라이선스

eot-bench-data·YODAS2·Zeroth-Korean은 CC BY 4.0, KLUE-WoS는 CC BY-SA 4.0(학습 대본도 같은 라이선스), Smart Turn은 BSD-2(미세조정 모델도 BSD-2), Qwen3-TTS는 Apache-2.0입니다. 자세한 출처는 [licenses/ATTRIBUTION.md](licenses/ATTRIBUTION.md)에 있습니다.
