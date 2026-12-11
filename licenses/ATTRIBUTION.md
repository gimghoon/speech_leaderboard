# 출처와 이용 조건

이 문서는 프로젝트가 쓰는 외부 자료와 조건을 정리합니다. 각 원문의 조건을 대체하지 않습니다. 학습용 합성 음성은 실제 사람의 목소리를 복제한 것이라 어디에도 공개하지 않습니다.

| 자료 | 출처 | 조건 | 이 프로젝트에서 공개한 것 |
|---|---|---|---|
| eot-bench 한국어 평가 자료 (Validation) | [livekit/eot-bench-data](https://huggingface.co/datasets/livekit/eot-bench-data) `ko` | CC BY 4.0 | 침묵 구간 주석(`data/ext_ko/*.jsonl`), 홈페이지 들어 보기용 짧은 음성 4개(`site/audio/ko__*`) |
| eot-bench 평가 코드 | [livekit/eot-bench](https://github.com/livekit/eot-bench) | 저장소 라이선스 참조 | fork [gimghoon/eot-bench `ko-extras`](https://github.com/gimghoon/eot-bench/tree/ko-extras): 원본에 보고 모듈(`extras.py`)·어댑터·한국어 결과를 더함 |
| YODAS2 한국어 (Test 원 음성) | [espnet/yodas2.1](https://huggingface.co/datasets/espnet/yodas2.1) `ko000` | CC BY 4.0 | 가공한 Test 400개 [gimghoon/ko-eot-bench-test](https://huggingface.co/datasets/gimghoon/ko-eot-bench-test) (CC BY 4.0, 원 영상 ID 표기) |
| KLUE-WoS (학습 대본 씨앗) | [klue/klue](https://huggingface.co/datasets/klue/klue) `wos` | CC BY-SA 4.0 | Gemini가 다시 쓴 대본 `data/train_tts/scripts.jsonl` (CC BY-SA 4.0) |
| Zeroth-Korean (TTS 참고 목소리) | [OpenSLR 40](https://www.openslr.org/40/) | CC BY 4.0 | 없음 (합성 음성은 비공개). v3의 Synth-Diag와 들어 보기 합성 음성 3개(`site/audio/t2_*`, `t3_*`)에도 사용 |
| Qwen3-TTS | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Apache-2.0 | 없음 (학습 음성 합성에만 사용) |
| Whisper large-v3-turbo | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | 없음 (Test 전사, 합성 음성 검사) |
| Silero VAD, wespeaker | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (MIT), [pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) (CC BY 4.0) | 각 조건 | 없음 (Test 화자 분리) |
| Smart Turn v3.2 | [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) | BSD-2-Clause (`SMART_TURN_MODEL_CARD.md`) | 미세조정 모델 [gimghoon/smart-turn-ko-v4](https://huggingface.co/gimghoon/smart-turn-ko-v4) (BSD-2-Clause) |
| MINDS-14 한국어 (v3) | [PolyAI/minds14](https://huggingface.co/datasets/PolyAI/minds14) | CC BY 4.0 (`MINDS14_DATASET_CARD.md`) | 없음 (v3 학습 데이터 생성에만 사용) |
| Gemini (대본 생성, Test 판정, Gemini Live 측정) | Google Gemini API | 서비스 약관 | 생성한 대본과 판정 결과 |

Test 가공·학습 데이터 생성·미세조정 코드, 문서와 홈페이지는 이 프로젝트에서 작성했습니다.
