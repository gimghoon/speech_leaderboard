# 관련 연구 정리

2026-12-09 조사, 12-11 v4 기준으로 시사점 갱신. 말차례 종료(EOT) 판단을 다루는 벤치마크·데이터셋·모델 연구를 찾아, 데이터와 라벨을 어떻게 만들었는지, 무엇으로 어떻게 평가했는지를 이 리더보드(기획서 [proposal_v4.md](proposal_v4.md))와 비교한다.

조사한 범위에서는 **한국어 말차례 종료 판단만 다루는 공개 벤치마크를 찾지 못했다.** 한국어가 들어간 공개 평가 자료는 LiveKit eot-bench의 `ko` 부분(377개)뿐이다. v4는 이를 통째로 Validation으로 쓰고, 유튜브 대화를 AI로 가공한 Test 400개를 새로 만들었다(v3는 Ext-dev/Ext-test로 나눠 썼다).

## 1. 한눈에 보기

| 연구 | 언어 | 데이터 | 과제 형태 | 지표 | 이 리더보드와 닮은 점 |
|---|---|---|---|---|---|
| LiveKit eot-bench | 14개 언어 (ko 포함) | 실제 사용자 발화. 100ms 이상 침묵마다 eot/hold 라벨 | 침묵 구간마다 과거 정보만 보고 판단 | Lat@5/10%, FCR@300/600ms (판단 규칙 전부 계산) | 평가기 정의를 그대로 따름 |
| TurnBench (SLT 2026) | 영어 | 성우 106명의 실제 대화 30h, 3인 주석 (Fleiss κ 0.78) | 시각을 찍어 내는 사건 검출 (EOT·끼어들기) | dev에서 FPR≤0.10이 되는 기준값을 정해 고정 → test 재현율, FPR 상한 0.15 | 정답 비공개 test, dev에서 정한 기준값 고정 |
| Full-Duplex-Bench v1 (ASRU 2025) | 영어 | 쉼 처리: 실제(Candor) 216개 + 합성(GPT-4o 대본 → ChatTTS 쉼 태그) 137개 | 쉼에서 모델이 끼어드는지 | Takeover Rate | 실제/합성을 따로 보고. Ext-test + Synth-Diag와 같은 구조 |
| OpenETD / SpeculativeETD | 영어 | 합성 12.2만 개 (MultiWOZ → TTS, 쉼·필러 삽입) + 실제 YouTube/Buckeye 9천 개 | Gap vs Pause 이진 분류, 100ms 단위 3종 분할 | F1, 정확도, IoU | 쉼 삽입 합성. 합성과 실제의 성능 차이를 직접 잼 |
| Easy Turn | 중국어 | 1,145h (실제 MagicData-RAMC + CosyVoice2 합성) | 발화 단위 4종 (complete/incomplete/backchannel/wait) | 종류별 정확도 | 테스트셋이 실제 1 : 합성 1 |
| BanglaTurn | 벵골어 | 팟캐스트 실제 음성 3.5만 개, 자동 라벨 후 1인 검수 | 8초 단위 이진 분류 | 정확도/F1, bootstrap CI | 언어 하나, 작은 test(319개), Smart Turn과 비교 |
| 터키어 EOT (arXiv 2611.25489) | 터키어 | 실제 영상통화(Real-TurnTurk) | 침묵이 시작될 때 판단 | 지연 시뮬레이션, 짝지은 cluster bootstrap | 텍스트 점수와 침묵 시간을 합쳐 같은 끊음 비율에서 지연을 줄임 |
| 다국어 VAP (LREC-COLING 2024) | 영어·중국어·일본어 | 실제 대화 | 연속 예측 | — | 한 언어로만 학습하면 다른 언어로 잘 안 옮겨감 |

## 2. 연구별 정리

### 2.1 LiveKit eot-bench
- 자료: Hugging Face `livekit/eot-bench-data`, 14개 언어의 실제 사용자 발화. 한 행이 한 사용자 말차례이고, 100ms 이상 침묵마다 `eot`(진짜 끝) 또는 `hold`(중간 멈춤) 라벨이 붙는다. 수집·주석 과정은 저장소에 적혀 있지 않다.
- 평가: 침묵 시점마다 그 시각까지의 음성(과 0.5초 늦은 전사)만 준다. 기준값·최소 대기·최대 대기 세 가지를 함께 탐색하고, 같은 격자에서 VAD 규칙도 채점한다. hold 구간은 0.2~5.0초만 쓴다.
- 지표: 지연 300/600ms에서 가장 낮은 끊음 비율, 끊음 5/10%에서 가장 짧은 평균 지연. AUC·AP는 참고용이고 순위에 쓰지 않는다.
- 참여 방식: 어댑터 클래스(`predict_batch` 또는 스트리밍용 `predict_turn`). README에는 외부 제출 절차가 없다.
- 주의: README(v1.1)와 블로그(v1)의 영어 수치가 서로 맞지 않고, 이유는 설명되어 있지 않다. 언어별 한국어 수치는 대화형 그림으로만 있어 읽지 못했다.

### 2.2 TurnBench (Sesame 외, IEEE SLT 2026)
- 자료: 영어 성우 106명(53쌍)이 방음 부스에서 나눈 실제 대화 154개, 약 30h. 대화 유형 6가지(잡담·과업·설명·협업·논쟁·서사)를 녹음 때 정해 통제 변수로 쓴다. 화자가 겹치지 않는 학습용 104h를 따로 둔다.
- 주석: 3명이 독립으로 17개 세부 라벨을 붙이고 7개로 묶는다. 2/3 이상이 ±200ms 안에서 일치한 것만 정답으로 남기고, 합의가 안 된 사건은 채점에서 뺀다. 100ms 단위 κ 0.77~0.80, Fleiss κ 0.78.
- 과제: EOT(말할 권리가 상대에게 넘어가는 시각)와 끼어들기를 사건 시각으로 낸다. 중간 멈춤은 음성 예시로 채점한다.
- 평가: 정답 시각 기준 [−0.25s, +3.0s] 안의 가장 이른 예측을 맞음으로 친다. 재현율, FPR, 지연 백분위수를 낸다. **기준값은 dev에서 FPR≤0.10을 지키는 범위에서 재현율이 가장 높은 값으로 정해 얼린 뒤 test에 쓴다.** dev 38개 대화(정답 공개), test 116개(음성만 공개).
- 리더보드: turnbench.sesame.com. 대화·화자별 사건 시각 JSON을 제출한다. test 재현율로 순위를 매기되 FPR 0.15를 넘으면 기준 안에 든 모든 제출보다 아래에 둔다.
- 결과: 기준 모델 14개 중 기준 안에서는 VAP가 두 과제 모두 가장 좋다. Smart Turn v3는 EOT 재현율 .752 / FPR .047 / 중앙 지연 1017ms. 소리 크기만 보는 VAD 계열은 FPR 기준을 넘는다.
- 한계(저자): 영어만, 스튜디오 녹음, 두 사람 대화.

### 2.3 Full-Duplex-Bench (Lin 외, ASRU 2025)
- 쉼 처리 항목은 v1.0에만 있다. v1.5는 겹침, v2.0은 실시간 WebRTC 시험관, v3.0은 머뭇거림이 섞인 도구 사용을 다룬다.
- 자극: 실제 Candor에서 말차례 안 쉼이 0.4~1.0초이고 겹침·맞장구가 없는 216개를 골라 사람이 검토했다. 합성은 GPT-4o 대본을 ChatTTS(화자 10명)로 읽히고 `[uv_break]` 태그로 쉼을 넣은 137개다.
- 지표: Takeover Rate. 모델이 1초 넘게, 두 단어 이상 말하면 끼어든 것으로 본다. 낮을수록 좋다.
- 결과: 대부분의 전이중 모델이 쉼에서 자주 끼어든다(Moshi 약 0.98). Gemini Live가 가장 낮지만(합성 약 0.26, Candor 약 0.31) 실제 자료에서 더 높다.
- 2026년 11월부터 Candor 부분은 BetterUp 저장소에서 승인을 받아야 받을 수 있고, 재배포가 금지되었다.

### 2.4 OpenETD / SpeculativeETD (POSTECH·HJ AILAB)
- 과제: 매 시각을 말하는 중(SU) / 멈춤(Pause, 같은 화자가 이어 감) / 간격(Gap, 말차례 끝)으로 나눈다. 200ms 넘는 침묵을 화자 분리 결과로 Pause와 Gap으로 라벨한다.
- 합성: MultiWOZ 대본을 Google Cloud TTS로 읽혔다. 세 가지 판이 있다.
  - V1: 쉼 없음.
  - V2: 짧은 머뭇거림을 쉼으로 늘림. 길이는 Erlang(k=3, λ=4.29)에서 뽑아 0.1~3.0초로 자름, 평균 0.70초.
  - V3: "um/uh" 같은 필러 뒤에 쉼을 넣고, 일부는 Gap으로 끝나지 않게 자름.
  - 길이 분포는 실제와 잘 맞았지만(KS 약 0.08~0.09) **쉼이 들어가는 위치는 덜 맞았다**(KS 0.238). 이 부분은 논문 요약본에서 읽은 값이다.
- 실제: YouTube 두 사람 대화와 Buckeye. 96개 표본을 3명이 검수해 자동 라벨과 85.4% 일치했다. YouTube 음성은 재배포하지 않고 주소와 내려받기 코드만 공개한다.
- 규모: 합성 122,481개(148h), 실제 8,987개(166h).
- **합성 → 실제 성능 하락**(합성+실제 섞어 학습):

  | 모델 | 이진 F1 (합성 → 실제) | 3종 분할 F1 (합성 → 실제) |
  |---|---|---|
  | VAP | 92.1 → 59.1 | 90.6 → 33.2 |
  | Wav2vec 2.0 (94M) | 99.2 → 75.2 | 94.7 → 58.4 |
  | SpeculativeETD | — | 94.0 → 45.6 |

- 기기 위 작은 GRU(약 20만 변수)가 침묵을 찾고, 200ms가 지나면 서버의 Wav2vec 2.0이 Gap/Pause를 가르는 구조다. 실제 음성에서 서버 호출을 26.7배 줄였다.
- 주의: 실제 자료를 "평가에만 쓴다"는 서술과 "섞어서 학습했다"는 서술이 논문 안에서 엇갈린다.

### 2.5 Easy Turn (NWPU ASLP·Huawei)
- 4종 라벨: complete(끝, 바로 응답 기대), incomplete(멈췄지만 안 끝남), backchannel(맞장구), wait(멈춰 달라는 요청).
- 학습 자료 1,145h. 실제는 MagicData-RAMC 대화를 Qwen2.5-32B와 TEN Turn Detection이 **둘 다 동의한** 라벨만 남겼다. 합성은 LLM 대본을 CosyVoice2로 읽히고, incomplete는 끝을 늘이거나 0~1초 쉼을 넣었다. ASR 오류율 0인 것만 남겼다.
- 테스트셋 800개(300/300/100/100), 실제와 합성 1:1, 사람이 라벨을 붙였다.
- 모델: Whisper-Medium 인코더 + Qwen2.5-0.5B. 전사를 먼저 낸 뒤 라벨을 낸다. 평균 정확도 95.75(전사 없이 바로 라벨을 내면 87.88).
- 주의: 합성 학습과 합성 test가 같은 CosyVoice2라 합성 점수가 낙관적일 수 있다. 실제/합성을 나눈 결과는 없다.

### 2.6 BanglaTurn (arXiv 2609.29371)
- 벵골어 팟캐스트를 화자 분리와 Silero VAD로 3~15초 조각으로 자르고, 화자가 바뀌기 직전 조각을 끝으로 본다. Gemini로 낸 제안과 합쳐 저자 1명이 전부 듣고 고쳤다. 주석자 간 일치도는 없다.
- 35,374개. test 319개는 학습에 쓰지 않은 팟캐스트에서 저자가 균형 있고 어려운 것으로 골랐다.
- 결과(정확도): Whisper-tiny 미세조정 84.33 [80.3, 88.1], Smart Turn v3 69.28 [63.9, 74.3].
- **한계로 적은 지름길:** 자르는 방식 때문에 두 종류의 끝 침묵 길이가 달랐고(끝 조각 중앙값 0.001초, 이어지는 조각 0.051초), 침묵만 보는 회귀로도 63.32%가 나왔다.

### 2.7 터키어 EOT (arXiv 2611.25489, 초록만 확인)
- 실제 터키어 두 사람 영상통화에서 말차례 끝과 중간 멈춤을 뽑아, 침묵이 시작될 때 둘을 가른다.
- 미세조정한 터키어 TurnGPT, 그대로 쓴 터키어 언어 모델, 배포된 다국어 판단기를 비교했다.
- 녹음·화자가 겹치지 않게 나누고, 짝지은 cluster bootstrap으로 검정했다.
- 침묵 시간 규칙에 텍스트 점수를 더하면, 같은 끊음 비율에서 평균 응답 지연이 줄었다.

### 2.8 다국어 VAP (Inoue 외, LREC-COLING 2024)
- 영어·중국어·일본어 실제 대화로 Voice Activity Projection 모델을 학습했다.
- 한 언어로만 학습한 모델은 다른 언어에서 잘 맞히지 못했다. 세 언어를 함께 학습하면 각 언어 전용 모델과 비슷했다.

### 2.9 그 밖에
- **TurnMaster** (NeurIPS 2026 워크숍, 초록만 확인): Taskmaster 대화를 합성 음성으로 만든 EOT 벤치마크. 머뭇거림과 긴 쉼을 넣은 판이 있고, 화자가 겹치지 않게 나눴다. 영역 밖 평가에 eot-bench를 썼다.
- **Talking Turns** (ICLR 2025): 사람 대화로 학습한 판정 모델로 오디오 기반 모델의 말차례 행동을 채점한다.
- **HumDial Challenge** (ICASSP 2026): 전이중 대화 트랙에서 끼어들기 응답률·지연, 거절률, 너무 이른 끼어듦 비율을 잰다.
- **다국어 판단 모델**: voxturn(14개 언어), Namo Turn Detector(23개 언어). 수치는 개발사가 스스로 낸 것이고, 한국어 지원 여부는 확인하지 않았다.
- **한국어 연구**: 서울 코퍼스로 말차례 교체 지점의 발화 속도·휴지·음높이를 분석하고 음성 인식의 휴지 기준을 검토한 한양대 석사논문이 있다. 한국어 침묵 기준값을 논의할 때 인용할 수 있다.

## 3. 이 리더보드에 주는 시사점

### 3.1 v4 결과로 본 시사점 (2026-12-11)

1. **평가 코드를 새로 짜지 않고 eot-bench를 fork했다.** 같은 데이터·같은 정의라 LiveKit이 잰 상용 모델 결과를 그대로 실을 수 있다. v3의 자체 평가기는 Smart Turn 725ms(공개 734ms)로 거의 같았지만, fork는 정확히 같다.
2. **합성 학습 → 실제 평가의 하락은 v4에서도 보였다.** OpenETD(합성 → 실제 F1 24~48점 하락)처럼, TTS로만 학습한 미세조정은 Validation(상담 통화)에서는 좋아졌지만(734 → 691ms) 분야가 다른 실제 Test에서는 확인되지 않았다(앞설 확률 76%). 원래 모델로 증류해 Validation이 나빠지지 않게 막은 것은 효과가 있었다(증류 0이면 721ms).
3. **분야 이동이 가장 큰 변수다.** 다국어 VAP가 언어 사이 이동이 어렵다는 것을 보였듯, 같은 한국어라도 상담 통화 → 유튜브 일상 대화로 바뀌자 모든 모델이 크게 느려졌다. 쉼 직후 한 시점으로 판단하는 모델은 침묵 규칙 근처로(Smart Turn AUC 0.84 → 0.59) 떨어졌고, 쉼 동안 계속 판단을 고치는 스트리밍 모델(Inworld SAVA, VAP)이 가장 잘 버텼다. TurnBench·Easy Turn처럼 여러 분야를 섞은 학습·평가가 필요하고, 단일 시점 판단보다 스트리밍 판단이 분야 이동에 강할 수 있다.
4. **AI 라벨 Test의 한계와 확인 방법.** BanglaTurn은 자동 라벨 뒤 1인 검수, OpenETD는 표본 검수 일치율을 냈다. v4 Test는 사람 확인이 없어서, 대신 오류 원인 후보(배경음, 화자 분리, 텍스트 정보)를 하나씩 걸러 결과가 같은지 확인했다. 사람이 녹음·라벨링한 Test(기획서 9장)로 다시 확인해야 한다.
5. **미리 정한 규칙과 짝지은 비교.** TurnBench는 dev에서 기준값을 정해 test에 고정하고, 터키어 연구는 짝지은 bootstrap을 쓴다. v4는 체크포인트 규칙·성공 기준을 결과 전에 정하고, 모든 비교를 짝지은 bootstrap으로 했다. 규칙을 놓친 체크포인트(step 345 대신 690)도 함께 공개했다.
6. **frontier 음성 모델은 아직 전용 판단기보다 느리다.** Gemini Live 939ms, OpenAI Realtime 824ms로 침묵 규칙(900ms) 수준이다. 작은 전용 모델(LiveKit v1.1 324ms)과 큰 대화 모델을 나누는 구조가 맞다.
7. **향후 확장:** 사람 녹음 Test, Easy Turn의 backchannel/wait 종류, 일상 대화 학습 데이터, 다국어 모델(voxturn, Namo) 추가 비교.

### 3.2 v3 때의 시사점 (참고)


1. **Synth-Diag를 순위에서 뺀 근거.** OpenETD에서 같은 모델이 합성에서 실제로 넘어가면 F1이 24~48점 떨어졌다. Easy Turn은 학습과 test가 같은 합성기라 낙관적일 수 있는데, K1이 Synth-Diag에서만 좋아진 것도 같은 문제다(같은 생성기). 실제/합성을 나란히 보고하는 방식은 Full-Duplex-Bench가 쓴 방식이다.
2. **대표 점수의 공정성.** eot-bench식 전체 탐색은 test 위에서 가장 좋은 규칙을 고르므로 낙관적이다. TurnBench처럼 dev에서 정한 규칙을 test에 그대로 쓰는 값(평가기의 `--fixed`, 기획서 4.1의 Fixed)이 실제 배포 성능에 더 가깝다. 두 값을 함께 보여 준다.
3. **끼워 넣은 흔적 점검.** BanglaTurn은 자르는 방식에서 생긴 침묵 길이 차이가 지름길이 되었다. 이 리더보드는 침묵 구간을 원본 배경음으로 채우고 모든 턴에 배경 소음을 깐다. 더 확실히 하려면 Synth-Diag에서 에너지·스펙트럼만 보는 단순 분류기가 우연 수준인지 확인한다.
4. **쉼 길이 분포.** 진단용 Synth-Diag는 지금처럼 4구간 균등 분포가 구간별 생존율을 보기에 맞다. 학습용 Train-auto는 OpenETD처럼 실제에 가까운 분포(평균 0.7초 안팎)를 섞는 것을 고려한다. 단어 사이 틈에 넣는 t2 방식은 OpenETD가 약했던 위치 문제를 어느 정도 덜어 준다.
5. **test 규모와 신뢰구간.** BanglaTurn 319개, Full-Duplex 쉼 세트 216+137개, Easy Turn 800개와 비교하면 Ext-test 188개도 비슷한 규모다. 모두 bootstrap 신뢰구간으로 보완한다. TurnBench와 터키어 연구는 화자·녹음 단위로 묶은 짝지은 bootstrap을 쓴다. eot-bench ko에 화자 정보가 있다면 화자 단위로 묶는 것을 고려한다(있는지는 확인하지 않음).
6. **라벨 신뢰도 보고.** TurnBench는 κ를, OpenETD는 표본 검수 일치율(85.4%)을 냈고, BanglaTurn은 1인 주석을 한계로 적었다. 합성 자료의 청취 검사(`tools/listen_sample.py`) 통과율을 같은 형식으로 보고한다.
7. **왜 한국어 전용 평가인가.** 다국어 VAP는 한 언어 모델이 다른 언어로 잘 옮겨가지 않음을 보였다. 반면 K1(한국어 적응)은 실제 음성에서 G1과 차이가 없었다. 학습 자료가 합성 위주라는 점이 원인 후보이고, OpenETD의 합성 → 실제 하락과 같은 방향이다.
8. **향후 확장.** Easy Turn의 backchannel/wait 종류, TurnBench의 끼어들기 과제, 다국어 모델(voxturn, Namo) 추가 비교.

## 4. 확인하지 못한 것

- 터키어 EOT 논문과 TurnMaster는 초록만 읽었다(전문 접근 실패).
- ACL 2026 long 2094는 OpenETD 검색에 함께 나와 같은 연구의 학회판으로 보이지만, PDF를 읽지 못해 확인하지 못했다.
- eot-bench 데이터 카드의 언어별 수집·주석 정보와 한국어 공개 수치(대화형 그림)는 읽지 못했다.
- OpenETD의 일부 수치(쉼 위치 KS, 학습 방식별 비교)는 논문 원문이 아니라 요약본에서 읽었다.

## 5. 출처

- LiveKit eot-bench: <https://github.com/livekit/eot-bench>, <https://livekit.com/blog/solving-end-of-turn-detection>, <https://livekit.com/blog/turn-detector-v1-1>
- TurnBench: <https://arxiv.org/abs/2608.25218>
- Full-Duplex-Bench: <https://arxiv.org/abs/2503.04721>, <https://github.com/DanielLin94144/Full-Duplex-Bench>
- SpeculativeETD / OpenETD: <https://arxiv.org/abs/2503.23439>, ACL 2026: <https://aclanthology.org/2026.acl-long.2094.pdf>
- Easy Turn: <https://arxiv.org/abs/2509.23938>, 테스트셋: <https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Testset>
- BanglaTurn: <https://arxiv.org/abs/2609.29371>
- 터키어 EOT: <https://arxiv.org/abs/2611.25489>, TurnTurk-GPT: <https://arxiv.org/abs/2610.42010>
- TurnMaster: <https://neurips.cc/virtual/2026/166971>
- 다국어 VAP: <https://aclanthology.org/2024.lrec-main.1036>
- Talking Turns: <https://arxiv.org/abs/2503.01174>
- HumDial Challenge: <https://arxiv.org/abs/2601.05564>
- XTurnix: <https://arxiv.org/abs/2610.04400>
- voxturn: <https://huggingface.co/AustinXiao/voxturn-v1>
- Namo Turn Detector: <https://dev.to/sagarkava/namo-turn-detection-v1-semantic-turn-detection-for-ai-voice-agents-4deg>
- Deepgram EOT 평가 방법: <https://deepgram.com/learn/evaluating-end-of-turn-detection-models>
- 한국어 말차례 교체 음성 특징(한양대): <https://repository.hanyang.ac.kr/handle/20.500.11754/168600>
