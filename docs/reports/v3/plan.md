# v3 구조 개편 · Codex 병렬 실행 및 감수 계획

이 문서는 [개발 방향](../../direction.md), [아키텍처 개요](../../architecture.md), [CLI와 설정](../../cli_and_config.md)의 확정 스펙을 **병렬 Codex CLI(`gpt-6.3-astra`) 구현 + Antigravity 감수·피드백 루프**로 실행하기 위한 내부 작업 계획서다. 로컬(Windows) 게이트 통과까지를 완료 범위로 하며, Colab L4 실행·검증 직전에서 마감한다.

## 1. 실행 단계 (Wave 0 → Wave 1 → 감수)

### Wave 0 · 계약·스캐폴드·가드 선행 고정 (단독 1워커)

병렬 워커 간 충돌과 호출처 누락(ISS-12)을 막기 위해 공용 계약과 안전장치 스크립트를 먼저 고정한다.

| 소유 경로 | 산출물 |
|---|---|
| `pyproject.toml` | `pydantic>=2.0` 의존성 추가, `backends/drama3/kernels/fitq_matmul.cu` package-data 반영, `pytest` 마커(`cuda`) 등록 |
| `src/drama_trainer/config/` | `schema.py`(`schema_version = 2`, `extra="forbid"`, `[pipeline]` on/off, v1 자동 변환), `loader.py`(`extends` 단일/리스트 + 순환 검사 + `resolved-config.toml`), `reports.py`(`stage-report.json`, 표준 종료 코드, `[단계/부품]` `Failure` 포맷) |
| `src/drama_trainer/core/contracts.py` | 4개 확장 슬롯 `Protocol`(`AdapterMethod`, `OptimizerFactory`, `TrainHook`, `ModelBackend`) 및 `StageResult`·`BatchMetrics` `dataclass` |
| `src/drama_trainer/core/registry.py` | 경량 문자열 레지스트리(`adapter`, `optimizer`, `hook`, `backend`) |
| `scripts/guards/` | `frozen.json`, `workstreams.json`, `check_frozen.py`, `check_boundaries.py`, `check_ownership.py`, `check_local.py`, `check_l4_report.py`, `baseline_l4.json` |

### Wave 1 · 직교 병렬 워커 (파일 소유권 비겹침)

Wave 0 통과(`check_local.py` PASS) 후 아래 4개 워커를 병렬 투입한다. 각 워커는 완료 전 `python scripts/guards/check_ownership.py --worker <id>`와 `python scripts/guards/check_local.py`를 통과해야 한다.

| 워커 | 담당 영역 | 독점 소유 경로 | 핵심 요구사항 |
|---|---|---|---|
| **W1 · Core Engine** | `run` 파이프라인·학습 루프·기본 슬롯·벤치마크 | `src/drama_trainer/core/pipeline.py`, `loop.py`, `adapters.py`, `optimizers.py`, `hooks.py`, `benchmark.py` | `backends/` import 절대 금지. 기존 `training.py`·`experiments.py`·`expert_compare.py`·`profiling.py` 로직을 슬롯 기반으로 분리·재조합. NaN/Inf 시 `step`·배치 ID·항별 손실 1줄 로그 후 `exit 6`. `fused` AdamW·`replay`·비동기 프리페치·버킷팅 무변경 유지 |
| **W2 · Drama 3 Backend** | 모델·커널·데이터/캐시·Say-A 격리 | `src/drama_trainer/backends/drama3/**` (`model/`, `kernels/`, `data/`, `say_a/`) | `fitq_matmul.cu`·`triton_delta.py` 바이트 무변경 이동. 기존 `prefix32`/`codec-v2` 캐시 키, `adapter.safetensors` 키·메타데이터, `DRAMA_CODEC_DEVICE` 동작 유지. Say-A 브리지 실패 시 `stderr` 끝부분 포함 출력 |
| **W3 · CLI & Presets** | 단일 `run` + 기존 개별 CLI + 프리셋 | `src/drama_trainer/cli.py`, `presets/**`, `train.example.toml`, `scripts/run_colab.sh` | `run --config` 추가 + 기존 11개 명령 100% 유지. `presets/l4-joint-packed64.toml` 등 일반 TOML 프리셋 제공. `resolved-config.toml`·`stage-report.json` 출력 연결. 기존 평면 모듈 제거 및 호환 여부 정리 |
| **W4 · Tests & Guards** | CPU 계약 테스트 + 기존 테스트 경로 정합성 | `tests/**` | Windows CPU에서 도는 설정(`schema_version` 1/2, `extends`, `extra="forbid"`), `run` 파이프라인(on/off·재개·`stage-report.json`), 4개 슬롯 계약 테스트, `[단계/부품]` 에러·`stderr` 캡처 테스트 추가. 기존 CUDA 테스트(`@pytest.mark.cuda`)는 import 경로와 시그니처(예: `int32`) 정합성 검증 |

*(주의: W3가 기존 평면 모듈 삭제를 수행할 때는 W1/W2 병합 직후 최종 정리 단계로 실행하거나, Wave 1 동안은 W3가 새 `cli.py`·`presets/`만 작성하고 구 모듈 제거는 통합 직후 1회 처리한다.)*

## 2. 불변 영역 해시 잠금 (`scripts/guards/frozen.json` 기준)

아래 파일은 1차 구조 개편에서 **바이트 단위 무변경**을 강제한다. `fitq_matmul.cu`와 `triton_delta.py`는 `src/drama_trainer/backends/drama3/kernels/`로 이동해도 SHA-256이 동일해야 한다.

| 기준 경로 | 목표 경로 | SHA-256 |
|---|---|---|
| `src/drama_trainer/fitq_matmul.cu` | `src/drama_trainer/backends/drama3/kernels/fitq_matmul.cu` | `07C752B9460AF4F7139323A96343565321AB5C18F263465DC21DFA76E25DF49F` |
| `src/drama_trainer/triton_delta.py` | `src/drama_trainer/backends/drama3/kernels/triton_delta.py` | `81D82C54A497B93431E30E8DAA58E67DE3198B31FC2FBFBC4E1906969052580E` |
| `native/backbone-overlay.patch` | 유지 | `6C46F671EFFAEC9A370E63F5A5070565EDFA5F45A63D17A189E9DF07436C776F` |
| `native/prefix.patch` | 유지 | `727C580F169C36F0315C553F3C3ABF6B18F5FD92231B6C59D22C4A89AA7931F9` |
| `native/say-a-core.patch` | 유지 | `E86F15D377F616AB5930D1FFD96CE955DEF0085BD2E2DA5FB8D23151C30B1A35` |
| `native/training.patch` | 유지 | `7A6CBB5F7BDB0147828DEE38B5CCAA6A797FBA82111C32EFE0DB9E0D0C74F91B` |
| `native/trainer_bridge.cpp` | 유지 | `73509CAB62891C0012E7AB963A503D98BC4BA16D45B64DA2284C0D5B513C3FA6` |
| `native/build_core.sh` | 유지 | `A6284A9A20FEB52E8A5F86561A681542B84E00B2CA69A60B94AD23A76AD4A30D` |

## 3. `scripts/guards/` 구현 스펙 (Wave 0에서 Codex 작성)

| 스크립트 | 동작 규칙 | 실패 조건 (exit != 0) |
|---|---|---|
| `check_frozen.py` | `frozen.json`의 각 파일(기준 경로 또는 목표 경로) SHA-256 검증 | 파일 누락 또는 해시 불일치 |
| `check_boundaries.py` | `src/drama_trainer/` 전체 AST 파싱: ① `config/`는 내부 모듈 미참조 ② `core/`는 `backends/` 미참조 ③ 순환 의존·미존재 내부 심볼 import 검사 | 경계 위반, 순환 import, 존재하지 않는 모듈/심볼 참조 |
| `check_ownership.py` | `--worker <id>`(및 선택 `--base <ref>`) 기준으로 `git diff --name-only`가 `workstreams.json` 허용 글롭 안에 있는지 검사 | 범위 외 파일 수정 |
| `check_local.py` | `ruff check` → `ruff format --check` → `check_frozen.py` → `check_boundaries.py` → `pytest -q -m "not cuda"` 순차 실행 후 요약 출력 | 어느 1개 단계라도 실패 |
| `check_l4_report.py` | Colab L4 실행 결과 JSON을 `baseline_l4.json`([L4 최적화 리포트](../l4_v2_optimized.md) 기준)과 대조 | L2/KL 상한 초과, `reload_equal != True`, 속도·VRAM 허용 회귀 초과 |

## 4. Antigravity 감수 체크리스트 (피드백 루프 기준)

### 자동 게이트 (Windows 로컬 · 실측 완료)
- [x] `python scripts/guards/check_local.py` 전체 PASS (`ruff check` PASS, `ruff format` 52 files PASS, `frozen` 8/8 PASS, `boundaries` PASS, `pytest -m "not cuda"` 112 passed, 7 skipped, 16 deselected)
- [x] `schema_version = 1` 기존 TOML과 `schema_version = 2` + `extends` TOML 모두 로드·검증 통과
- [x] `drama-trainer run --config ... --dry-run`이 `resolved-config.toml`과 `stage-report.json` 생성 확인
- [x] 기존 개별 명령 11개 `--help` 및 인자 호환성 확인

### 핫패스 · ISS-12 재발 방지 정적 감수 (완료)
- [x] `fitq_matmul.cu`·`triton_delta.py`·`native/*` 8개 파일 SHA-256 바이트 일치, `packed_cuda.py`·`parity.py` 0 diff, `fitq_weights.py`·`backbone.py`·`tower.py`·`joint.py` import 경로 외 연산·융합(`wqkv`/`w13`)·`int32` 인자 무변경 확인
- [x] `prefix32`·`codec-v2` 캐시 키 생성식, `adapter.safetensors` 텐서 키·메타데이터, `step-*.pt` 체크포인트 `identity` 식 1:1 동일 확인
- [x] `replay()` 경로 `load_optimizer_state()`로 `fused` AdamW 복원 확인
- [x] Windows 원자적 파일 저장(`_atomic_write` / `atomic_save` temp close 후 `os.replace`) 및 `backends/drama3` import 시 자동 등록 보강 완료
- [x] 매 스텝 동기화 추가 없음 (스텝당 1회 요약 전송 유지) 및 NaN/Inf 1줄 로그·Say-A `stderr` 20줄 캡처 확인

## 5. 최종 마감: Colab L4 인수인계 검증 목록

Windows 감수 완료 후 Colab L4에서 아래 순서로 실행해 `check_l4_report.py`로 판정한다.

1. `bash scripts/run_colab.sh setup reference_repo/say-a` → 83 passed, 28 subtests passed 이상 (실패 0건)
2. `drama-trainer verify --config <l4.toml> --json` → `semantic` L2 ≤ 0.05 / KL ≤ 0.05, `codebook` L2 ≤ 0.025 / KL ≤ 0.02, `reload_equal = True`
3. `drama-trainer benchmark --config <l4.toml> --longest --json` 및 `--mixed` → `l4_v2_optimized.md` 대비 속도·VRAM 회귀 없음
4. `drama-trainer run --config <l4.toml>` (1 epoch 또는 단축 검증) → `resolved-config.toml`·`stage-report.json` 생성 및 LoRA 추론 오버헤드 ~2% 이내 확인
5. `python scripts/guards/check_l4_report.py <combined_l4_result.json>` → 전체 PASS 판정
