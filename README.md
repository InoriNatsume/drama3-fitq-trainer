# Drama 3 FITQ Trainer

Drama 3 FITQ 2.0 모델의 Backbone 마지막 8층과 Audio Tower에 어댑터를 공동 학습하고, 최신 학습 기법과 전용 CUDA/Triton 커널을 동일 조건으로 벤치마크하는 **Drama 3 전용 학습·최적화 툴킷**이다. ([Colab 실행 절차](docs/colab_quickstart.md))

## 핵심 구조와 실측 요약

| 영역 | 내용 |
|---|---|
| **소비자급 CLI · TOML 규약** | `drama-trainer run --config` 한 방 실행, `[pipeline]` 단계별 on/off, 선택적 `extends` 프리셋, `pydantic` v2 검증, `resolved-config.toml` · `stage-report.json` 자동 기록 *(GUI 없음 · 다른 학습 프로젝트에도 그대로 이식 가능한 규약)* |
| **4개 확장 슬롯** | 코어 학습 루프 수정 없이 **Adapter · Optimizer · Train Hook · Model/Inference Backend** 교체 및 A/B 비교 |
| **내장 학습 파이프라인** | FITQ2 타일 디코더, PyTorch Audio Codec, 토크나이저 및 0~31층 스트리밍 추출기를 내장해 `validate → cache → train → export` 실행 |
| **Colab L4 실측 (3,790건 · ~4시간)** | 전체 캐시 **13분 03초** (Codec 6분 15초 · 0~31층 6분 48초), 4 epoch 학습 **17분 35초** (**556.2 ms/step**, 17.08 GiB alloc), 추론 LoRA 오버헤드 **+0.33%** ([L4 실측 03](docs/reports/l4_03_native_pipeline.md)) |

## 문서

| 시작점 | 확인할 내용 |
|---|---|
| [개발 방향](docs/direction.md) | 툴킷 목표 3기둥, 확장·최적화 로드맵, 성능 기준선, 환경 역할 분담 |
| [아키텍처 개요](docs/architecture.md) · [전문가 모드](docs/expert_modes.md) | 4계층 구조, 4개 확장 슬롯, 32층 분할 파이프라인, `scripts/guards/` 자동 게이트, MoE 커널 모드 |
| [CLI와 설정](docs/cli_and_config.md) · [샘플 TOML](train.example.toml) · [L4 프리셋](presets/l4-joint-packed64.toml) | `run --config` 일괄 실행, `[pipeline]` on/off, `extends` 프리셋, 개별 명령 |
| [검증 설계](docs/verification_and_benchmark.md) · [L4 실측 03](docs/reports/l4_03_native_pipeline.md) | 검증·벤치마크 기준과 L4 실측([01 기준선](docs/reports/l4_01_baseline.md) · [02 커널 최적화](docs/reports/l4_02_kernel_opt.md) · [03 내장 파이프라인](docs/reports/l4_03_native_pipeline.md)) |
| [기술 이슈 기록](issue/technical_issues.md) | 개발·검증 중 발생한 이슈 및 원인 기록 |
| [출처 및 라이선스](CREDITS.md) | 기반 모델·커널·참고 프로젝트 라이선스 |

## 향후 과제

- **최신 학습 기법 실험 (확장 슬롯 활용)**: `Muon` 본 학습 A/B 비교, 숨소리·무음 구간 `masked loss` 훅, 신규 어댑터(DoRA·SVD 초기화 등) 및 하이퍼파라미터 근거 확보.
- **보이스 클론 보존 및 회로 분석(XAI/MI)**: LoRA 학습 후 보이스 클론 능력 유지 기법 검토 및 내부 회로 분석.
- **커널 최적화 심화**: `torch.library` 커스텀 op 등록, CUDA Graph 및 `nsys`/`ncu` 기반 커널 고도화 (`sample`/`clone`/`serve`·`verify`는 `native/` C++ 추론 브리지 사용).

## 라이선스

- **본 저장소**: [CC BY-NC-SA 4.0](LICENSE) (외부 구성 요소 및 출처는 [CREDITS.md](CREDITS.md) 참조)
- **기반 모델**: Fish Audio Drama 3 ([Fish Audio Community License 1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)) — *Built with Fish Audio*
- **Special thanks to** [applepines/say-a](https://github.com/applepines/say-a)
