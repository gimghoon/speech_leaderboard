# v4 학습 대본 (`scripts.jsonl`)

Smart Turn 미세조정용 전화 말투 대본입니다. 한 줄이 말차례 하나입니다.

- **만든 방법:** KLUE-WoS(train) 고객 발화와 직전 상담원 말을 씨앗으로 Gemini가 다시 썼습니다(`traindata/make_llm_scripts.py`, `prompt_version`, `llm` 필드). 숫자는 한글 읽기로 씁니다.
- **유형 비율:** 종결형 뒤 이어 말하기 40%, 숫자·철자 25%, 짧은 마무리 20%, 연결어미·필러 15% (`docs/failure_analysis_v4.md` 4절).
- **필드:** `segments`는 쉼으로 나뉜 조각, `labels`는 각 조각 뒤 쉼의 라벨(마지막만 `eot`), `context`는 직전 상담원 말, `seed`는 원래 KLUE-WoS 발화.
- **라이선스:** KLUE-WoS(CC BY-SA 4.0)에서 파생했으므로 CC BY-SA 4.0입니다.

음성은 `traindata/make_tts_v4.py`가 Qwen3-TTS 기본 모델로 Zeroth-Korean 화자(CC BY 4.0) 목소리를 복제해 만듭니다. 실제 사람 목소리를 복제한 것이라 **합성 음성은 공개하지 않습니다.**
