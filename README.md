# 한국어 말차례 종료 판단 리더보드

김지훈 · 202220760

- 저장소: [gimghoon/speech_leaderboard](https://github.com/gimghoon/speech_leaderboard)
- 리더보드 사이트: <https://gimghoon.github.io/speech_leaderboard/>
- Synth-Diag 데이터셋: [gimghoon/ko-eot-synth-diag](https://huggingface.co/datasets/gimghoon/ko-eot-synth-diag) (합성, CC BY 4.0, 카드: [docs/synth_diag_card.md](docs/synth_diag_card.md))
- 재현 노트북(Colab): [04_evaluate](https://colab.research.google.com/github/gimghoon/speech_leaderboard/blob/main/notebooks/04_evaluate.ipynb) · [03_train_k1](https://colab.research.google.com/github/gimghoon/speech_leaderboard/blob/main/notebooks/03_train_k1.ipynb)
- **v4 (12월 11일):** 기획서 [docs/proposal_v4.md](docs/proposal_v4.md) · 평가기 [eot-bench fork `ko-extras`](https://github.com/gimghoon/eot-bench/tree/ko-extras) · Test [gimghoon/ko-eot-bench-test](https://huggingface.co/datasets/gimghoon/ko-eot-bench-test) (AI 라벨 400개) · 미세조정 모델 [gimghoon/smart-turn-ko-v4](https://huggingface.co/gimghoon/smart-turn-ko-v4) · 학습 대본 [data/train_tts](data/train_tts/README.md)
- 이전 버전(MInDS-14 파일럿, 10월 29일): 태그 [`v1-pilot`](https://github.com/gimghoon/speech_leaderboard/tree/v1-pilot)

한국어 음성 대화에서 사용자가 잠깐 멈출 때는 **기다리고(HOLD)**, 정말 말을 끝냈을 때는 **빠르게 종료(END)** 를 판단하는지 평가하는 리더보드입니다. 직접 녹음 없이 공개 자료만 씁니다. 기획서: [docs/proposal_v3.md](docs/proposal_v3.md) (v2와 설계 검토: `docs/proposal_v2.md`, `docs/design_review.md`) · 관련 연구: [docs/related_work.md](docs/related_work.md)

## 데이터 구성

| 세트 | 출처 | 규모 | 용도 |
|---|---|---|---|
| **Ext-test** | LiveKit eot-bench-data `ko`의 고정 절반 | 188개 | **주 순위** |
| Ext-dev | 같은 자료의 나머지 절반 | 189개 | 판단 규칙·체크포인트 선택 |
| Synth-Diag | Zeroth-Korean test 화자 낭독에 쉼 삽입·문장 이어붙이기 ([Hugging Face](https://huggingface.co/datasets/gimghoon/ko-eot-synth-diag)) | 400개 | 긴 멈춤 진단 전용 (**합성**, 순위 제외) |
| Train-auto | MINDS-14 ko 실제 멈춤 + Zeroth-Korean 쉼 삽입·이어붙이기 + TTS 머뭇거림(선택) | 생성량 조절 | 학습 |

Ext-dev와 Ext-test는 학습에 쓰지 않습니다. 정답이 공개된 자료라서, 제출은 코드로 받고 운영자가 다시 실행합니다(규칙: 기획서 5장).

## 현재 결과 (Ext-test, 대표 점수 Lat@5%)

| 모델 | Lat@5% | Lat@10% | FCR@300ms | FCR@600ms |
|---|---|---|---|---|
| Smart Turn K1 (K1, 한국어 적응) | 718ms [537, 814] | 527ms | 23.7% | 8.1% |
| Smart Turn v3.2 (G1) | 723ms [546, 832] | 536ms | 21.0% | 8.6% |
| 침묵 규칙 (R1) | 800ms [700, 1200] | 700ms | 59.7% | 16.1% |

짝지은 bootstrap에서 Smart Turn(G1)이 침묵 규칙보다 Lat@5%가 짧을 확률은 98.9%입니다. K1은 실제 음성(Ext-test)에서 G1과 차이가 없고(49%), 합성 긴 멈춤(Synth-Diag)에서는 Lat@5% 2630 → 2227ms로 좋아졌습니다(99.2%, 같은 생성기라 낙관적). 학습 방법: `python -m k1.train --train data/train_auto/train.jsonl --out runs/k1 --epochs 1 --lr 5e-6 --distill 0.5 --evals-per-epoch 8` (기획서 6.1).

전체 표(Ext-dev, Synth-Diag 포함)는 `site/leaderboard.md`에 있습니다.

## 폴더

```
docs/proposal_v3.md          기획서 (현재)
docs/related_work.md         관련 연구 정리와 시사점
docs/annotation_guideline.md 정답 작성 지침: A부 라벨 정의·청취 검사 / B부 녹음 주석(향후)
evaluator/                   실시간 평가기, 지표, 리더보드 집계
baselines/                   침묵 규칙, Smart Turn
traindata/                   Train-auto·Synth-Diag 생성기
tools/fetch_ext_ko.py        eot-bench ko 내려받기 → data/ext_ko
tools/split_ext_ko.py        Ext-dev / Ext-test 고정 분할
tools/listen_sample.py       합성 자료 청취 검사 표본과 집계
tools/make_listen_clips.py   홈페이지 "들어 보기" 퀴즈 음성 (Ext-dev + Synth-Diag)
k1/                          K1: Smart Turn 미세조정 (ONNX→PyTorch 변환, 학습, ONNX 내보내기)
site/                        홈페이지 (GitHub Pages 정적 사이트, leaderboard.json을 읽어 그림)
licenses/                    외부 자료 출처와 이용 조건 (ATTRIBUTION.md)
tools/prepare_audio.py, build_annotations.py, data/prompts.csv, docs/recording_protocol.md
                             직접 녹음 세트(향후 확장)용
```

## 데이터 준비

```bash
pip install -r requirements.txt
python tools/fetch_ext_ko.py data/ext_ko          # eot-bench ko 377개 (CC BY 4.0)
python tools/split_ext_ko.py data/ext_ko          # → data/ext_ko/dev.jsonl, test.jsonl
# Synth-Diag: Hugging Face에서 받기 (아래 생성 명령과 같은 파일)
hf download gimghoon/ko-eot-synth-diag --repo-type dataset --local-dir data/synth_diag --include 'diag.jsonl' 'audio/*.wav'
# 또는 Zeroth-Korean test 분할로 직접 생성 (쉼 길이 4구간 균등, 말차례당 쉼 1개)
python -m traindata.make_train_auto extract-zeroth data/sources/zeroth_test test.parquet
python -m traindata.make_train_auto build --zeroth data/sources/zeroth_test --out data/synth_diag \
       --n-t2 200 --n-t3 200 --seed 7 --pause-bins 0.3-0.6,0.6-1.2,1.2-2,2-3 --single-split diag
python tools/listen_sample.py data/synth_diag/diag.jsonl --per-kind 10 --out work/listen_diag   # 청취 검사
```

## 평가기 (`evaluator/`)

[livekit/eot-bench](https://github.com/livekit/eot-bench)와 같은 정의로 채점합니다. 침묵 구간마다 0.1초 간격으로 모델에 과거 음성만 주고, 판단 규칙(기준값 × 최소 대기 × 최대 대기) 5,454개를 모두 계산해 대표 점수를 뽑습니다.

| 지표 | 의미 |
|---|---|
| **Lat@5%** (대표) | 생각 멈춤을 끊는 비율이 5% 이하일 때 가장 짧은 평균 응답 지연 |
| Lat@10% | 같은 방식, 허용 10% |
| FCR@300ms / FCR@600ms | 평균 지연이 300/600ms 이하일 때 가장 낮은 끊음 비율 |

```bash
# 한 번 실행한 점수 파일로 dev/test를 따로 채점할 수 있습니다 (turn_id로 맞춤)
python -m evaluator.run   --detector baselines/smart_turn.py:SmartTurn --annotations data/ext_ko/annotations.jsonl \
                          --audio-dir data/ext_ko/audio --out scores/smart_turn/ext_ko.jsonl
python -m evaluator.score --annotations data/ext_ko/dev.jsonl --scores scores/smart_turn/ext_ko.jsonl \
                          --dataset ext_dev --name "Smart Turn v3.2 (G1)" --out reports/smart_turn__ext_dev.json
python -m evaluator.score --annotations data/ext_ko/test.jsonl --scores scores/smart_turn/ext_ko.jsonl \
                          --dataset ext_test --name "Smart Turn v3.2 (G1)" --fixed 0.91,0.6,1.5 \
                          --out reports/smart_turn__ext_test.json      # --fixed: Ext-dev에서 고른 (θ,d,T)
python -m evaluator.score --annotations data/ext_ko/test.jsonl --vad-rule --dataset ext_test \
                          --name "VAD silence rule (R1)" --out reports/vad_rule__ext_test.json
python -m evaluator.leaderboard reports/*.json --primary ext_test --out site/leaderboard.json
python tests/test_metrics.py
```

**검증:** Ext-ko에서 VAD 규칙 점수는 eot-bench 공개 한국어 수치와 완전히 일치합니다. Smart Turn v3.2는 Lat@5% 725ms(공개 734ms)로 거의 일치합니다. 자세한 비교는 `docs/proposal_v2.md` 4.4에 있습니다. Ext-test는 188개라 Lat@5% 신뢰구간 폭이 약 300ms입니다. 100ms 안팎의 차이는 구분하기 어렵습니다.

## 학습 데이터 Train-auto (`traindata/`)

```bash
python -m traindata.make_train_auto extract-zeroth data/sources/zeroth train0.parquet   # Zeroth-Korean (CC BY 4.0)
python -m traindata.align_words data/sources/zeroth          # 선택, Colab GPU: Whisper 단어 시각
python -m traindata.make_train_auto build --zeroth data/sources/zeroth --minds ../minds-ko-korean-only-v1 \
       --out data/train_auto --n-t2 2000 --n-t3 2000
python -m traindata.make_tts_turns --backend melo --out data/train_auto_t4   # 선택, Colab: TTS 머뭇거림
```

| 종류 | 내용 |
|---|---|
| t1 | MINDS 실제 멈춤. 자동 라벨 중 침묵 구간이 실제로 조용한 것만 사용 |
| t2 | 문장 중간 단어 사이 틈에 쉼 삽입 |
| t3 | 같은 화자의 문장 2~3개를 쉼을 두고 이어 붙임 |
| t4 | TTS로 만든 필러와 자기 수정 |

공통 처리:
- 끝 침묵은 4~5초입니다.
- 침묵 구간은 원본 배경음으로 채우고, 모든 턴에 배경 소음을 깔아서 끼워 넣은 흔적이 단서가 되지 않게 했습니다.
- dev 분할은 화자(t4는 대본) 단위로 나눴습니다.

참가자 모델은 `evaluator/api.py`의 `Detector`를 상속해 `predict(audio, t, silence_dur) -> 확률`만 구현하면 됩니다. 예시는 `baselines/`에 있고, 전체 흐름은 `notebooks/04_evaluate.ipynb`(평가, CPU)와 `notebooks/03_train_k1.ipynb`(K1 학습, GPU)에 있습니다.

## 홈페이지 (`site/`)

정적 사이트 하나(`index.html`, `style.css`, `app.js`)가 `site/leaderboard.json`과 `site/listen.json`을 읽어 리더보드 표, FCR–지연 곡선, 멈춤 길이별 생존율, 들어 보기 퀴즈를 그립니다.

```bash
python -m evaluator.leaderboard reports/*.json --primary ext_test --out site/leaderboard.json   # 점수 갱신
python tools/make_listen_clips.py                                                              # 퀴즈 음성
python -m http.server 8765 --directory site                                                    # 로컬 미리보기
```

`main`에 `site/` 변경을 push하면 GitHub Actions(`.github/workflows/pages.yml`)가 `site/` 폴더만 GitHub Pages로 배포합니다(저장소 설정 → Pages → Source: GitHub Actions).
