---
language:
- ko
license: cc-by-4.0
pretty_name: Korean EOT Synth-Diag (synthetic long-pause diagnostic set)
task_categories:
- audio-classification
tags:
- end-of-turn
- turn-taking
- voice-activity
- synthetic
- korean
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: audio/*
---

# Korean EOT Synth-Diag

한국어 말차례 종료(End-of-Turn) 판단 모델이 **1~3초의 긴 멈춤에서 기다릴 수 있는지** 진단하는 **합성** 평가 세트입니다.
[한국어 말차례 종료 판단 리더보드](https://gimghoon.github.io/speech_leaderboard/)([코드](https://github.com/gimghoon/speech_leaderboard))의 보조 세트이며, **순위 산정에는 쓰지 않습니다.**

> ⚠️ **합성 자료입니다.** 실제 낭독 음성에 사람이 아닌 프로그램이 쉼을 끼워 넣었습니다. 실제로 생각하며 멈출 때의 억양·숨소리·머뭇거림 단서가 없으므로, 실제 대화 성능의 대리 지표로 쓰지 마세요.

## 왜 만들었나

주 평가 세트인 [livekit/eot-bench-data](https://huggingface.co/datasets/livekit/eot-bench-data) 한국어 377개에는 1초 이상 멈춤(hold)이 채점 hold 382개 중 18개(4.7%)뿐입니다. 그래서 긴 멈춤에서의 행동은 실제 자료로 평가할 수 없어, 멈춤 길이를 통제한 합성 세트를 따로 만들었습니다.

## 구성

| 항목 | 값 |
|---|---|
| 말차례 | 400개 (t2 200 + t3 200) |
| 화자 | 10명 (Zeroth-Korean **test** 분할만 사용, 학습 데이터와 화자 겹침 없음) |
| 총 길이 | 약 1.9시간, 16 kHz mono WAV |
| hold 구간 | 573개 (0.25~2.98초) |
| 넣은 쉼 길이 구간 | 0.3–0.6 / 0.6–1.2 / 1.2–2 / 2–3초 = 93 / 100 / 101 / 99개 |
| 분할 | `test` 하나 (진단 전용) |

- **t2 (`mid_pause`)**: 한 문장의 단어 경계(앞뒤 15% 제외)에 쉼을 1개 넣습니다. 문장이 끝나지 않았으니 기다려야 합니다.
- **t3 (`post_addition`)**: 같은 화자의 두 문장을 쉼으로 이어 붙입니다. 첫 문장이 문법적으로 완결돼도 말이 이어지는, 판단이 더 어려운 경우입니다.
- 원본 음성에 원래 있던 0.25초 이상의 자연스러운 멈춤도 hold로 표시합니다. 그래서 hold 수(573)가 말차례 수(400)보다 많습니다.

### 태그

`mid_pause` 200, `post_addition` 200, `long_pause`(1.5초 이상 hold 포함) 165, `post_end_noise`(말이 끝난 뒤 키보드·물건 소리 같은 짧은 잡음) 64.

## 만든 방법

생성 코드: [`traindata/make_train_auto.py`](https://github.com/gimghoon/speech_leaderboard/blob/main/traindata/make_train_auto.py), [`traindata/synth.py`](https://github.com/gimghoon/speech_leaderboard/blob/main/traindata/synth.py)

```bash
python -m traindata.make_train_auto build --zeroth data/sources/zeroth_test --out data/synth_diag \
    --n-t2 200 --n-t3 200 --seed 7 --pause-bins 0.3-0.6,0.6-1.2,1.2-2,2-3 --single-split diag
```

끼워 넣은 흔적이 정답 단서가 되지 않도록 다음을 지켰습니다.

1. 쉼은 디지털 무음(0)이 아니라 **원본 녹음의 잡음 수준에 맞춘 생성 배경음(room tone)** 으로 채웁니다.
2. 모든 이음새에 8 ms equal-power crossfade를 넣어 딸깍 소리가 나지 않게 합니다.
3. 자르는 위치는 단어 사이의 실제 틈 중앙에 맞추고, 틈이 없으면 그 위치는 쓰지 않습니다(단어를 자르지 않음).
4. 모든 말차례에 무작위 음량(−8~+2 dB)과 잔잡음을 더하고, 끝에 4~5초 배경음을 붙입니다.

배경음과 잡음은 프로그램이 생성한 것이며 다른 데이터셋에서 가져오지 않았습니다.

## 정답과 검증

- 쉼을 넣은 위치가 곧 정답입니다(마지막 침묵 = `eot`, 그 앞 = `hold`).
- 사람이 직접 듣고 확인하는 청취 검사 절차(종류별 무작위 표본, 90% 통과 기준)는 [정답 작성 지침 A4](https://github.com/gimghoon/speech_leaderboard/blob/main/docs/annotation_guideline.md)에 있습니다. 검사 결과는 저장소의 지침 문서에 기록합니다.

## 파일 형식

```
diag.jsonl            # 평가기 입력 형식 (audio_path = audio/<turn_id>.wav)
audio/<turn_id>.wav   # 16 kHz mono
audio/metadata.jsonl  # Hugging Face 뷰어용 (file_name + 같은 필드)
```

한 줄 예시:

```json
{"turn_id": "t2_00000", "speaker_id": "zeroth:118", "duration_s": 11.287, "kind": "t2",
 "sources": ["118_003_1325"], "tags": ["mid_pause"],
 "silence_spans": [{"start": 3.86, "end": 4.427, "label": "hold"}, {"start": 7.239, "end": 11.287, "label": "eot"}]}
```

`sources`는 원본 Zeroth-Korean 발화 ID입니다.

## 사용법

```python
from huggingface_hub import snapshot_download
path = snapshot_download("gimghoon/ko-eot-synth-diag", repo_type="dataset")
# 리더보드 평가기: python -m evaluator.run ... --annotations {path}/diag.jsonl --audio-dir {path}/audio
```

## 주의할 점

- **같은 생성기 편향**: 리더보드의 K1 모델은 같은 생성기로 만든 학습 데이터(Train-auto)로 미세조정했습니다. 그래서 K1의 Synth-Diag 점수는 **낙관적**입니다.
- **실제 멈춤과 다름**: 실제로 생각하며 멈출 때의 단서가 없어, 그런 단서를 쓰는 모델은 실제보다 불리하게 나올 수 있습니다.
- **낭독체**: 원본이 낭독 음성이라 대화체 억양과 다릅니다.

## 라이선스와 출처

- 이 데이터셋: **CC BY 4.0**
- 원본 음성: [Zeroth-Korean](https://www.openslr.org/40/) (OpenSLR 40, CC BY 4.0), Hugging Face의 [kresnik/zeroth_korean](https://huggingface.co/datasets/kresnik/zeroth_korean) test 분할에서 가져왔습니다.
- 변경 사항: 발화를 자르고, 쉼(생성 배경음)을 넣고, 같은 화자의 발화를 이어 붙이고, 음량·잡음을 더했습니다.
