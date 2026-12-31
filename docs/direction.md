# 개발 방향

Drama 3 FITQ 2.0 모델을 대상으로 **최신 학습 기법과 전용 커널 최적화를 자유롭게 도입하고 동일 조건으로 벤치마크하는 Drama 3 전용 학습·최적화 툴킷**을 만든다. 멀티모델 범용 프레임워크는 만들지 않는다. 대신 CLI·TOML·리포트·벤치마크 규약은 향후 DiT 등 다른 학습 프로젝트에도 그대로 복제해 쓸 수 있게 표준화한다.

## 1. 핵심 목표 3기둥

| 기둥 | 설계 목표 | 다른 프로젝트 이식성 |
|---|---|---|
| **1. 소비자급 CLI · TOML 규약** | 단일 명령(`run --config`), `[pipeline]` 단계별 명시적 on/off, 숨은 GPU 기본값 제거, 일반 TOML `extends` 프리셋, `pydantic` v2 검증, `resolved-config.toml` · `stage-report.json` · TensorBoard *(GUI 없음)* | 규약과 스키마 패턴을 그대로 이식 |
| **2. 학습 기법 실험 구조** | 코어 학습 루프와 **Adapter · Optimizer · Train Hook · Model/Inference Backend** 4개 슬롯을 분리해 최신 기법을 파일 1개 + TOML 전환만으로 A/B 비교 | 경계 패턴 공유, 구현은 Drama 3 전용 |
| **3. 전용 최적화 · 벤치마크 하네스** | Drama 3·FITQ 전용 CUDA/Triton 커널을 범용성 제약 없이 극한 최적화하고, 수치 오차(`verify`)·속도·VRAM(`benchmark`)·프로파일링(`nsys`/`ncu`)을 동일 잣대로 자동 판정 | 벤치마크·리포트 규격 공유, 커널은 100% 전용 |

## 2. 로드맵과 현재 상태

| 트랙 | 내용 | 현재 상태 |
|---|---|---|
| **툴킷 뼈대 · 규약** | 4계층 분리(`config`/`core`/`backends/drama3`/`cli`), `run --config` 일괄 실행·재개, 4개 확장 슬롯, `scripts/guards/` 자동 게이트 | **완료** ([L4 실측 03](reports/l4_03_native_pipeline.md)) |
| **내장 학습 파이프라인** | FITQ2 디코더, PyTorch Audio Codec, 토크나이저 및 0~31층 스트리밍 추출기(`validate → cache → train → export`) | **완료** ([L4 실측 03](reports/l4_03_native_pipeline.md)) |
| **학습 기법 · 품질 실험** | `Muon` 본 학습 비교, 숨소리·무음 구간 `masked loss` 훅, 신규 어댑터(DoRA·SVD 초기화 등), 보이스 클론 보존 정규화 | **다음 단계** (확장 슬롯에 순차 도입) |
| **전용 커널 최적화** | `torch.library` 커스텀 op 등록, CUDA Graph·`nsys`/`ncu` 프로파일링 기반 커널 고도화 (`sample`/`clone`/`serve`·`verify`는 `native/` C++ 브리지 사용) | **다음 단계** |

## 3. 설계 · 호환성 · 관측성 원칙

- **단방향 경계**: `config/`는 내부 모듈을 참조하지 않고, `core/`는 `backends/`를 참조하지 않는다(`backends → core → config`).
- **아티팩트 · 설정 호환**: `prefix32`·`codec-v2` 캐시 키, `adapter.safetensors` 텐서 키·메타데이터, `step-*.pt` 체크포인트 구조를 유지한다. `schema_version = 2`를 기본으로 하되 `schema_version = 1` 설정도 자동 변환해 지원한다.
- **최소 관측성 3원칙** *(핫 루프 동기화 덤프 금지)*:
  1. `pydantic` 검증으로 시작 전 오타·범위 오류를 차단하고 실제 적용 설정을 `resolved-config.toml`에 저장한다.
  2. 오류는 `[단계/부품]` 형식으로 원인을 표시하고, 외부 프로세스 실패 시 `stderr` 끝부분을 함께 출력한다.
  3. 단계 경계 요약은 `stage-report.json`에 남기고, 학습 중 NaN/Inf 발생 시 해당 `step`·배치 ID·항별 손실을 1줄 로그로 출력 후 즉시 중단한다.

## 4. 현재 L4 성능 기준선 (3,790건 · ~4시간)

모든 커널·학습 기법 변경은 아래 실측 기준선([L4 실측 03](reports/l4_03_native_pipeline.md) · [L4 실측 02](reports/l4_02_kernel_opt.md)) 대비 수치·속도 회귀 여부를 `scripts/guards/`로 확인한다.

| 항목 | 현재 L4 실측 | 기준 상한 |
|---|---:|---:|
| CUDA · 단위 · 계약 `pytest` | **202 passed, 0 failed, 28 subtests** | 실패 0건 |
| 자체 캐시 (3,761 고유 행: Codec + 0~31층) | **13분 03초** (Codec 6분 15초 · Prefix 6분 48초, peak 2.23 GiB) | — |
| 4 Epoch 학습 (`packed64`, `ckpt=False`, `bucket=True`) | **17분 35초** (**556.2 ms/step**, 17.08 GiB alloc) | ≤ 579.7 ms/step |
| `verify` (`packed64`) | `semantic` L2 **0.01110** / KL **0.00169**, `codebook` L2 **0.00477** / KL **0.00095**, `reload_equal = True` | `semantic` ≤ 0.05, `codebook` ≤ 0.025/0.02 |
| 추론 LoRA 오버헤드 (`DRAMA_CODEC_DEVICE=cuda`) | `sample` **+0.33%** (1.87×), `serve` **+0.33%** (1.82×) | ≤ +2% |

## 5. 환경 역할 분담

- **로컬 PC (Windows)**: 설계, 코드·문서 편집, `scripts/guards/check_local.py`(린트·포맷·경계·불변 해시·CPU 단위/계약 테스트).
- **원격 GPU (Google Colab L4)**: 의존성 설치, 가중치 다운로드, CUDA 테스트, `benchmark`·본 학습·추론 검증.
- 개인 설정, 실행 기록, 비교 음성, 로컬 벤치마크 로그는 `local/`(Git 제외)에 보관한다.
