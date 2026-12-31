# Drama 3 FITQ Trainer

Drama 3 FITQ 2.0 모델의 Backbone 마지막 8층과 Audio Tower에 어댑터를 공동 학습한다. v2 기본 설정에서는 Say-A 브리지 없이 캐시를 만들고 학습할 수 있다. ([Colab 실행 절차](docs/colab_quickstart.md))

## 캐시와 Say-A

| 선택 | 실행 경로 |
|---|---|
| `[cache] backend = "native"` (v2 기본) | PyTorch 코덱, 토크나이저, 동봉한 FITQ2 디코더로 0~31층 출력 생성 |
| `[cache] backend = "say_a"` (v1 변환 기본) | Say-A 브리지로 캐시 생성. Audio Tower 단독 학습도 지원 |
| Say-A가 필요한 작업 | `say_a` 캐시, `verify`, `sample`, `clone`, `serve`, [두 경로 수치 대조](scripts/guards/check_b_parity.py) |

## 문서

| 시작점 | 확인할 내용 |
|---|---|
| [개발 방향](docs/direction.md) | 프로젝트 목적, 3기둥 설계 원칙, L4 무회귀 기준선, 후속 Say-A 독립 계획 |
| [아키텍처 개요](docs/architecture.md) · [전문가 모드](docs/expert_modes.md) | 4계층 구조, 4개 확장 슬롯, `scripts/guards/` 자동 게이트, MoE 커널 모드 |
| [CLI와 설정](docs/cli_and_config.md) · [샘플 TOML](train.example.toml) | `run --config` 일괄 실행, `[pipeline]` on/off, 선택적 `extends` 프리셋, 개별 명령 |
| [검증 설계](docs/verification_and_benchmark.md) · [L4 리포트 (초기](docs/reports/l4_v1_baseline.md) · [최적화)](docs/reports/l4_v2_optimized.md) | 검증 기준과 L4 초기·최적화 실측 보고서 |
| [기술 이슈 기록](issue/technical_issues.md) | 개발·검증 중 발생한 이슈 및 원인 기록 |
| [출처 및 라이선스](CREDITS.md) | 기반 모델·패치·참고 프로젝트 라이선스 |

## 추후 과제

- **추론 독립 구현**: Say-A 합성 결과를 기준으로 음질과 속도 비교([개발 방향](docs/direction.md)).
- **데이터셋 숨소리 포착 및 전처리**: 학습 음성에서 숨소리를 탐지·분리하는 방법 조사 및 전처리 파이프라인 검토.
- **보이스 클론 능력 보존 및 회로 분석(XAI/MI)**: LoRA 학습 후에도 보이스 클론 능력을 유지하는 방법 검토와 모델 내부 보이스 클론 회로 분석(XAI/MI).
- **설계·기술 선택 및 학습 설정 근거 확보**: 외부 예시 설정에 의존 중인 하이퍼파라미터와 기술·설계 선택에 대한 자체 비교·검증 근거 확보.
- **Muon 본 학습 테스트**: 구현된 `torch.optim.Muon` 경로로 본 학습을 실행해 AdamW 대비 수렴과 음질 비교.

Built with Fish Audio

이 프로젝트의 자체 저작물에는 [CC BY-NC-SA 4.0](LICENSE)을 적용한다. 모델과 외부 구성 요소의 조건은 각각의 원본 라이선스를 따른다.
