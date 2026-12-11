Validation = eot-bench ko 377개 말차례 · ko-extras@568b3f6 · 2026-12-11 13:39

| # | 모델 | 종류 | Lat@5% (ms) | 95% CI | Lat@10% (ms) | 끊음@600ms (%) | p90 지연 (ms) | 말차례 끊음 (%) | Test Lat@5% (ms) | 측정 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | LiveKit Turn Detector v1.1 | 공개 모델 | 324 | 245–402 | 234 | 1.8 | 200 | 4.8 | – | LiveKit 공개 |
| 2 | LiveKit Turn Detector v1.1-mini | 공개 모델 | 410 | 317–578 | 285 | 3.4 | 1500 | 5.0 | 2148 | LiveKit 공개 |
| 3 | Smart Turn KO v4 (fine-tuned) | 미세조정 | 691 | 607–791 | 534 | 8.4 | 960 | 4.5 | 2170 | 우리 |
| 4 | Smart Turn KO v4 step 690 (rule pick) | 미세조정 | 700 | 556–776 | 486 | 6.8 | 1000 | 4.5 | 2292 | 우리 |
| 5 | Inworld SAVA | 공개 모델 | 710 | 615–762 | 572 | 8.4 | 700 | 4.0 | 1900 | LiveKit 공개 |
| 6 | ultraVAD | 공개 모델 | 731 | 651–834 | 636 | 12.0 | 1000 | 3.7 | – | LiveKit 공개 |
| 7 | SmartTurn v3.2 | 공개 모델 | 734 | 644–825 | 586 | 9.7 | 1000 | 4.0 | 2356 | LiveKit 공개 |
| 8 | Soniox | 상용 STT | 786 | 591–899 | 615 | – | 1000 | 4.5 | – | LiveKit 공개 |
| 9 | VAP (silent agent) | 공개 모델 | 800 | 686–899 | 642 | 11.8 | 1000 | 4.0 | 2091 | LiveKit 공개 |
| 10 | OpenAI GPT Realtime 2 | Frontier | 824 | 715–928 | 668 | – | 1500 | 3.7 | – | LiveKit 공개 |
| 11 | Gradium | 상용 STT | 830 | 722–989 | 685 | 15.2 | 1000 | 4.2 | – | LiveKit 공개 |
| 12 | VAD baseline | 규칙 | 900 | 800–1500 | 700 | 15.2 | 900 | 4.0 | 2500 | 평가기 계산 |
| 13 | Gemini Live | Frontier | 939 | 933–1115 | 939 | – | 1000 | 2.9 | 2500 | 우리 2026-12-09 |
