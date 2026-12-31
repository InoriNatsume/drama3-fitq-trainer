# Drama 3 FITQ Trainer

Drama 3 FITQ 2.0 모델의 Backbone 마지막 8층과 Audio Tower에 LoRA를 공동 학습하는 도구다. 현재 버전(v1)은 코덱 인·디코딩, 앞 32층 상태 추출, 비교 합성에 고정 커밋의 Say-A 브리지 패치를 사용한다. ([Colab 실행 절차](docs/colab_quickstart.md))

| 시작점 | 확인할 내용 |
|---|---|
| [v1 범위](docs/v1_scope.md) · [장기 로드맵](docs/v2_roadmap.md) | 현재 v1 범위와 향후 Say-A 분리·모듈화 계획 |
| [아키텍처 개요](docs/architecture.md) · [전문가 모드](docs/expert_modes.md) | 파일 위치, 설계 경계, 학습용 MoE 커널 모드 |
| [CLI와 설정](docs/cli_and_config.md) · [샘플 TOML](train.example.toml) | 지원 명령, 주요 옵션, 설정 예시 |
| [검증 설계](docs/verification_and_benchmark.md) · [L4 리포트 (v1](docs/reports/l4_v1_baseline.md) · [v2)](docs/reports/l4_v2_optimized.md) | 검증 기준과 L4 초기(v1)·최적화(v2) 실측 보고서 |
| [기술 이슈 기록](issue/technical_issues.md) | 개발·검증 중 발생한 이슈 및 원인 기록 |
| [출처 및 라이선스](CREDITS.md) | 기반 모델·패치·참고 프로젝트 라이선스 |

## 추후 과제

- **Say-A 의존 분리 및 모듈화**: 현재 고정 Say-A 패치·브리지 의존을 단계적으로 분리하고, 추후 신규 모델·양자화·커널·학습 기법을 교체할 수 있는 구조 검토([장기 로드맵](docs/v2_roadmap.md)).
- **데이터셋 숨소리 포착 및 전처리**: 학습 음성에서 숨소리를 탐지·분리하는 방법 조사 및 전처리 파이프라인 검토.
- **보이스 클론 능력 보존 및 회로 분석(XAI/MI)**: LoRA 학습 후에도 보이스 클론 능력을 유지하는 방법 검토와 모델 내부 보이스 클론 회로 분석(XAI/MI).
- **설계·기술 선택 및 학습 설정 근거 확보**: 외부 예시 설정에 의존 중인 하이퍼파라미터와 기술·설계 선택에 대한 자체 비교·검증 근거 확보.
- **Muon 본 학습 테스트**: 구현된 `torch.optim.Muon` 경로로 본 학습을 실행해 AdamW 대비 수렴과 음질 비교.

Built with Fish Audio

이 프로젝트의 자체 저작물에는 [CC BY-NC-SA 4.0](LICENSE)을 적용한다. 모델과 외부 구성 요소의 조건은 각각의 원본 라이선스를 따른다.
