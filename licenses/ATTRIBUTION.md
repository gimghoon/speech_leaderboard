# 출처와 이용 조건

이 문서는 프로젝트가 쓰는 외부 자료와 조건을 정리합니다. 각 원문의 조건을 대체하지 않습니다. 모델 가중치(Smart Turn 원본, K1 미세조정본)와 학습용 합성 음성(Train-auto)은 이 저장소에 올리지 않습니다.

| 자료 | 출처 | 조건 | 이 저장소에 포함된 것 |
|---|---|---|---|
| eot-bench 한국어 평가 자료 | [livekit/eot-bench-data](https://huggingface.co/datasets/livekit/eot-bench-data) `ko` | CC BY 4.0 | 침묵 구간 주석과 dev/test 분할(`data/ext_ko/*.jsonl`), 홈페이지 들어 보기용 짧은 음성 4개(`site/audio/ko__*`) |
| eot-bench 평가 정의 | [livekit/eot-bench](https://github.com/livekit/eot-bench) | 저장소 라이선스 참조 | 같은 정의를 다시 구현한 코드(`evaluator/`). 원본 코드는 복사하지 않음 |
| Zeroth-Korean | [OpenSLR 40](https://www.openslr.org/40/) | CC BY 4.0 | Synth-Diag 주석(`data/synth_diag/diag.jsonl`), 들어 보기용 합성 음성 3개(`site/audio/t2_*`, `t3_*`) |
| MINDS-14 한국어 | [PolyAI/minds14](https://huggingface.co/datasets/PolyAI/minds14) | CC BY 4.0 (`MINDS14_DATASET_CARD.md`) | 없음 (학습 데이터 생성에만 사용) |
| Smart Turn v3.2 | [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) | BSD-2-Clause (`SMART_TURN_MODEL_CARD.md`) | 없음 (실행 시 내려받음) |

평가기, 분할·합성 도구, K1 학습 코드, 문서와 홈페이지는 이 프로젝트에서 작성했습니다.
