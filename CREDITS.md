# 출처 및 라이선스

**Built with Fish Audio**

- **본 저장소**: [CC BY-NC-SA 4.0](LICENSE) (자체 구현 학습 도구 및 Say-A 파생 패치·FWHT 원형 포함)
- **Say-A 파생 고지**: Copyright 2026 Say-A Contributors · [native/NOTICE](native/NOTICE) · 패치 4종([say-a-core](native/say-a-core.patch), [training](native/training.patch), [prefix](native/prefix.patch), [backbone-overlay](native/backbone-overlay.patch))

## Say-A 파생 구현

| 위치 (`src/drama_trainer/backends/drama3/` 기준) | Say-A `4fe7f08` 기반 변경 사항 (CC BY-NC-SA 4.0) |
|---|---|
| [kernels/fitq2_decode.cuh](src/drama_trainer/backends/drama3/kernels/fitq2_decode.cuh) | `native/fitq2/kernels/fitq2_decode.cuh`의 CPU·GPU 함수 한정자와 MSVC 지원 조정 |
| [codec/](src/drama_trainer/backends/drama3/codec/) | Drama 3 Modded-DAC을 PyTorch로 이식 |
| [prefix/](src/drama_trainer/backends/drama3/prefix/) | `prompt.cpp`의 대본 구성과 임베딩 규칙을 0~31층 추출에 적용 |

## 원본 및 참고 자료

| 출처 | 용도 | 라이선스 |
|---|---|---|
| [applepines/say-a (`4fe7f08`)](https://github.com/applepines/say-a/tree/4fe7f082d9929517850f0dc3c2096dbebb90ee26) | Native FITQ 연산·엔진 패치 기반, FWHT 원형 | [CC BY-NC-SA 4.0](https://github.com/applepines/say-a/blob/4fe7f082d9929517850f0dc3c2096dbebb90ee26/LICENSE) · [NOTICE](https://github.com/applepines/say-a/blob/4fe7f082d9929517850f0dc3c2096dbebb90ee26/NOTICE) |
| [Fish Audio / Drama 3](https://huggingface.co/fishaudio/drama-3) · [fish-speech](https://github.com/fishaudio/fish-speech) · [기술 보고서](https://arxiv.org/abs/2610.18010) | 기반 모델 구조·토크나이저·코덱 | [Fish Audio Community License 1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) |
| [applepines 4.00bpw](https://huggingface.co/applepines/drama3-fitq2-4.00bpw) · [2.73bpw](https://huggingface.co/applepines/drama3-fitq2-2.73bpw) | FITQ 2.0 양자화 배포 모델 | Fish Audio Community License 1.0 (각 저장소 LICENSE·Notice 적용) |
| [Morrowmake/fitq](https://github.com/Morrowmake/fitq) | FITQ 2.0 형식 참고 (코드 미포함) | 원본 저장소 라이선스 |
| [forestsource/Drama3-gguf-trainer (`f60c4d4`)](https://github.com/forestsource/Drama3-gguf-trainer/tree/f60c4d431ec462967864e550f7f2161f186c9b18) | 캐싱·비교 실험 참고 (코드 미포함) | 별도 라이선스 미명시 |
| [speech.cpp-for-dram3-trainner (`9a6916c`)](https://github.com/forestsource/speech.cpp-for-dram3-trainner/tree/9a6916cfbbe267e161410a33efaef202cd77f650) · [nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) · [ggml (`2e03212`)](https://github.com/nyosegawa/ggml/tree/2e0321200c448d94b3528ff69e432125967a8430) | 전처리·어댑터 구조 참고 (코드 미포함) | MIT |
| [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) | TOML·CLI 흐름 참고 (코드 미포함) | Apache-2.0 |
