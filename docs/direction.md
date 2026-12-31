# 개발 방향

Drama 3 FITQ 2.0 모델을 대상으로 **최신 학습 기법과 전용 커널 최적화를 자유롭게 도입·벤치마크하는 Drama 3 전용 학습 툴킷**을 목표로 한다. 멀티모델 범용 프레임워크는 만들지 않는다. 대신 CLI·TOML·리포트 규약은 다른 학습 프로젝트에도 그대로 복제해 쓸 수 있게 표준화한다.

## 1. 핵심 기둥

| 기둥 | 범위 | 타 프로젝트 이식성 |
|---|---|---|
| **소비자급 CLI·TOML 규약** | 단일 실행(`run --config`), `[pipeline]` 단계별 명시적 on/off, 선택적 `extends` 프리셋, `pydantic` v2 검증, `resolved-config.toml`, `stage-report.json`, TensorBoard *(GUI 없음)* | 규약과 스키마 패턴을 그대로 이식 |
| **학습 기법 실험 구조** | 학습 루프와 **Adapter · Optimizer · Train Hook · Model/Inference Backend** 4개 경계를 분리해 새 기법을 코어 수정 없이 교체·비교 | 경계 패턴 공유, 구현은 Drama 3 전용 |
| **전용 최적화·벤치마크 하네스** | Drama 3·FITQ 전용 CUDA/Triton 커널 및 추론/코덱 백엔드 격리 + 동일 조건 수치(`verify`)·속도·VRAM(`benchmark`)·프로파일링(`nsys`/`ncu`) 비교 | 검증·리포트 규격 공유, 커널은 100% 전용 |

## 2. 단계 구분과 현재 목표

| 단계 | 목표 | Say-A 의존성 | 완료 기준 |
|---|---|---|---|
| **1차 · 구조 개편 (현재)** | 기존 코드베이스를 4계층 학습툴 구조(`config/`, `core/`, `backends/drama3/`, `cli.py`)로 분리·재조합하고 `run` 일괄 파이프라인과 `scripts/guards/` 자동 게이트 구축 | `backends/drama3/say_a/`로 격리해 기존 동작 100% 유지 | Windows 로컬 게이트 통과 후, Colab L4에서 [L4 최적화 리포트](reports/l4_v2_optimized.md) 수치 재현 이상 |
| **2차 · 독립·기법 확장 (후속)** | 격리된 Say-A 백엔드를 정답 기준선으로 두고 FITQ2 디코더·코덱·0~31층·추론 자립, 신규 전용 커널, 최신 학습 기법(숨소리 마스킹, Muon 본 학습, 클론 보존 등) 비교 | 부품별 1:1 수치·속도 대조 후 단계적 제거 | 기존 Say-A 기준선 대비 `verify` L2/KL 상한 및 속도·품질 기준 충족 |

## 3. 무회귀 및 호환성 원칙

- **불변 영역 유지**: 1차 구조 개편에서는 검증된 CUDA/Triton 커널 수식과 `native/` 브리지 패치를 변경하지 않고 격리·래핑만 수행한다.
- **아티팩트 호환**: 기존 `prefix32`·`codec-v2` 캐시 키, `adapter.safetensors` 텐서 키·메타데이터, `step-*.pt` 체크포인트 규약을 유지한다.
- **설정 호환**: `schema_version = 2`(단계별 on/off + `extends`)를 기본으로 하되 기존 `schema_version = 1` TOML도 자동 변환해 지원한다.
- **최소 관측성**: `pydantic` 즉시 차단 + `resolved-config.toml` 기록, `[단계/부품]` 에러 표기 및 브리지 `stderr` 노출, `stage-report.json` 요약과 NaN 시 1줄 로그로 원인을 특정한다. 핫 루프에 동기화 덤프는 넣지 않는다.

## 4. L4 무회귀 기준선

기준 실측은 [L4 최적화 리포트](reports/l4_v2_optimized.md)를 따른다.

| 항목 | 합격 기준 |
|---|---|
| CUDA · 네이티브 테스트 | 83 passed, 28 subtests passed (실패 0건) |
| `verify` (`packed64`) | `semantic` L2 ≤ 0.05 (기준 0.01255) · KL ≤ 0.05 (0.00202), `codebook` L2 ≤ 0.025 (0.00437) · KL ≤ 0.02 (0.00084), `reload_equal = True` |
| 학습 속도 · VRAM (`packed64`, `ckpt=False`) | `longest` ~1,499.6 ms / 17.47 GiB, `bucket=True` `mean` ~522.6 ms / 13.82 GiB, 1 epoch ~5분 12초 (658.9 ms/step) 회귀 없음 |
| 추론 LoRA 오버헤드 (`DRAMA_CODEC_DEVICE=cuda`) | 순정 Say-A 대비 ~2% 이내 (`sample` ~1.89×, `serve` ~1.85×) |

## 5. 환경 역할 분담

- **로컬 PC (Windows)**: 설계, 소스·문서 편집, `ruff`·AST 경계·불변 해시·CPU 단위/계약 테스트(`scripts/guards/`).
- **원격 GPU (Google Colab L4)**: 의존성 설치, 가중치 다운로드, `native/` 빌드, CUDA 테스트, `verify`·`benchmark`·본 학습·추론 검증.
- 개인 설정, 실행 기록, 로컬 벤치마크 로그는 `local/`(Git 제외)에 보관한다.
