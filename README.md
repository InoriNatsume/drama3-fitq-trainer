# Drama 3 FITQ Trainer

Drama 3 FITQ 2.0 양자화 모델용 LoRA 학습 도구다. ([Colab 실행 절차](docs/colab_quickstart.md))

## 문서

| 시작점 | 확인할 내용 |
|---|---|
| [개발 방향](docs/direction.md) | 프로젝트 목적, 확장·최적화 계획, 성능 기준선 |
| [아키텍처 개요](docs/architecture.md) · [전문가 모드](docs/expert_modes.md) | 4계층 구조, 확장 슬롯, 32층 분할 파이프라인, MoE 커널 모드 |
| [CLI와 설정](docs/cli_and_config.md) · [샘플 TOML](train.example.toml) · [L4 프리셋](presets/l4-joint-packed64.toml) | `run --config` 실행, `[pipeline]` 설정, 프리셋, 개별 명령 |
| [검증 설계](docs/verification_and_benchmark.md) · [L4 실측 01](docs/reports/l4_01_baseline.md) · [02](docs/reports/l4_02_kernel_opt.md) · [03](docs/reports/l4_03_native_pipeline.md) | 검증·벤치마크 기준 및 L4 실측 보고서 |
| [기술 이슈 기록](issue/technical_issues.md) | 개발·검증 중 발생한 이슈 및 원인 기록 |
| [출처 및 라이선스](CREDITS.md) | 기반 모델·커널·참고 프로젝트 라이선스 |

## 향후 과제

- **학습 기법 실험**: `Muon` 본 학습 비교, 숨소리·무음 구간 전처리 및 `masked loss`, 신규 어댑터와 하이퍼파라미터 근거 확보.
- **보이스 클론 보존 및 회로 분석(XAI/MI)**: LoRA 학습 후 보이스 클론 능력 유지 기법 검토 및 내부 회로 분석.
- **커널 최적화**: `torch.library` 커스텀 op, CUDA Graph, `nsys`/`ncu` 기반 커널 고도화.

## 라이선스

- **본 저장소**: [CC BY-NC-SA 4.0](LICENSE) (외부 구성 요소 및 출처는 [CREDITS.md](CREDITS.md) 참조)
- **기반 모델**: Fish Audio Drama 3 ([Fish Audio Community License 1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)) — *Built with Fish Audio*
- **Special thanks to** [applepines/say-a](https://github.com/applepines/say-a)
