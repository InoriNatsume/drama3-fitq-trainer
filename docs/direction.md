# 개발 방향

Drama 3 FITQ 2.0 모델을 대상으로 최신 학습 기법과 전용 커널 최적화를 도입하고 동일 조건으로 벤치마크하는 전용 학습·최적화 도구다. 멀티모델 범용 프레임워크는 만들지 않으며, CLI·TOML·리포트·벤치마크 규약만 다른 학습 프로젝트에도 재사용할 수 있도록 분리한다.

## 1. 설계 목표

| 영역 | 방향 | 재사용 범위 |
|---|---|---|
| **CLI · TOML 규약** | `run --config` 단일 실행, `[pipeline]` 단계별 on/off, `extends` 프리셋, `pydantic` v2 검증, `resolved-config.toml` · `stage-report.json` | 규약과 스키마 패턴 재사용 |
| **학습 기법 확장 구조** | 코어 학습 루프에서 **Adapter · Optimizer · Train Hook · Model/Inference Backend** 4개 슬롯을 분리해 TOML 전환만으로 A/B 비교 | 계약 경계 재사용, 구현은 Drama 3 전용 |
| **전용 최적화 · 벤치마크** | Drama 3·FITQ 전용 CUDA/Triton 커널 최적화와 `verify`·`benchmark`·프로파일링 자동 회귀 판정 | 벤치마크·리포트 형식 재사용, 커널은 전용 |

## 2. 진행 상태와 다음 단계

| 트랙 | 내용 | 상태 |
|---|---|---|
| **4계층 구조 · 규약** | `config`/`core`/`backends/drama3`/`cli` 분리, `run --config` 일괄 실행·재개, 4개 확장 슬롯, `scripts/guards/` 검증 | 완료 ([L4 실측 03](reports/l4_03_native_pipeline.md)) |
| **내장 학습 파이프라인** | FITQ2 디코더, PyTorch Audio Codec, 토크나이저, 0~31층 스트리밍 추출기(`validate → cache → train → export`) | 완료 ([L4 실측 03](reports/l4_03_native_pipeline.md)) |
| **학습 기법 · 품질 실험** | `Muon` 본 학습 비교, 숨소리·무음 구간 전처리 및 `masked loss` 훅, 신규 어댑터, 보이스 클론 보존 정규화 | 다음 단계 |
| **전용 커널 최적화** | `torch.library` 커스텀 op, CUDA Graph, `nsys`/`ncu` 기반 커널 고도화 | 다음 단계 |

## 3. 구조 · 호환성 · 관측성 원칙

- **단방향 경계**: `config/`는 내부 모듈을 참조하지 않고, `core/`는 `backends/`를 참조하지 않는다(`backends → core → config`).
- **호환성**: `prefix32`·`codec-v2` 캐시 키, `adapter.safetensors` 키·메타데이터, `step-*.pt` 체크포인트 구조를 유지한다. `schema_version = 2`를 기본으로 하며 `schema_version = 1` 설정도 자동 변환한다.
- **최소 관측성**:
  1. 시작 전 `pydantic` 검증으로 설정 오류를 차단하고 실제 적용 설정을 `resolved-config.toml`에 기록한다.
  2. 오류는 `[단계/부품]` 형식으로 원인을 표시하고, 외부 프로세스 실패 시 `stderr` 끝부분을 함께 출력한다.
  3. 단계 요약은 `stage-report.json`에 남기고, 학습 중 NaN/Inf 발생 시 `step`·배치 ID·항별 손실을 1줄 로그로 출력 후 즉시 중단한다.

## 4. 회귀 기준선

모든 커널·학습 기법 변경은 `scripts/guards/baseline_l4.json`과 `scripts/guards/check_l4_report.py`로 수치·속도 회귀 여부를 확인한다. 최신 L4 실측은 [L4 실측 03](reports/l4_03_native_pipeline.md)을 참고한다.
