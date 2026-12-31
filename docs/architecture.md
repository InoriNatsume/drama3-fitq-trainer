# 아키텍처 개요

Drama 3의 앞부분(Codec + Backbone 0~31층)은 사전 캐시로 고정하고, 뒷부분(Backbone 32~39층 + Audio Tower 13층)에 어댑터를 공동 학습한다. [개발 방향](direction.md)에 따라 코드베이스를 **4개 계층과 4개 확장 슬롯**으로 분리·재조합한다.

```mermaid
flowchart LR
  CLI["cli.py (run + 개별 명령)"] --> CFG["config/ (pydantic v2 · extends · stage-report)"]
  CLI --> CORE["core/ (pipeline · loop · 4개 슬롯 · benchmark)"]
  CORE --> BE["backends/drama3/"]
  BE --> CACHE["data/cache.py"]
  CACHE -->|native| CODEC["codec/ + prefix/prompt.py"] --> P["prefix/extractor.py"]
  P --> K["kernels/fitq2_decode.cuh"]
  CACHE -->|say_a| S["say_a/"] --> B["build/drama_bridge"]
```

## 1. 목표 디렉터리 구조

| 구역 | 위치 | 역할 | 의존 규칙 |
|---|---|---|---|
| **설정·리포트 규약** | `src/drama_trainer/config/` | `pydantic` v2 TOML 스키마(`schema_version = 2` + v1 호환), `extends` 로더, `resolved-config.toml`, `stage-report.json` | 내부 최하위 (외부 모듈 미참조) |
| **코어 엔진·계약** | `src/drama_trainer/core/` | `run` 파이프라인 오케스트레이터, 학습 루프, 4개 확장 슬롯 `Protocol`·레지스트리, 기본 어댑터/옵티마이저/훅, GPU 계측·벤치마크 | `config/`만 참조 (`backends/` import 금지) |
| **Drama 3 전용 백엔드** | `src/drama_trainer/backends/drama3/` | `model/`(32~39층 Backbone·Audio Tower·공동 손실), `kernels/`(FITQ2·CUDA·Triton), `data/`(CSV/WAV·캐시), `say_a/`(브리지·추론·`verify`) | `core/`·`config/` 참조 (`backends → core → config` 단방향) |
| **CLI 진입점** | `src/drama_trainer/cli.py` | 단일 `run --config` 및 기존 개별 명령 연결 | `config/`·`core/`·`backends/` 조합 |
| **프리셋 · 가드 스크립트** | `presets/` · `scripts/guards/` | 자주 쓰는 일반 TOML 프리셋 파일, 자동 안전장치·게이트 스크립트 | CLI 및 검증 도구로 실행 |
| **네이티브 브리지** | `native/` | 고정 Say-A 커밋 기반 `build/drama_bridge` 패치·빌드 스크립트 | `backends/drama3/say_a/`에서만 호출 |

## 2. 4개 확장 슬롯 (`typing.Protocol` + 경량 레지스트리)

코어 학습 루프를 수정하지 않고 최신 학습·최적화 기법을 교체·비교하기 위한 경계다. 1차 개편에서는 기존 Drama 3 기본 구현만 각 슬롯에 연결한다.

| 슬롯 | 계약 위치 | 기본 연결 구현 | 확장 대상 |
|---|---|---|---|
| **Adapter** | `core/contracts.py` | FP32 LoRA (`adapter.safetensors` 기존 키 호환) | DoRA, HydraLoRA, SVD 초기화 등 |
| **Optimizer & Scheduler** | `core/contracts.py` | fused AdamW · `torch.optim.Muon` · `cosine`/`constant` | 신규 옵티마이저, EMA, WSD 등 |
| **Train Hook** | `core/contracts.py` | 기존 gradient 계측·채취 훅 | 숨소리 masked loss, 클론 보존 정규화, 커스텀 로깅 |
| **Model / Inference Backend** | `core/contracts.py` | Drama 3 FITQ, `native`·`say_a` 캐시 | 독립 추론, 신규 커널 |

### 32층 분할 캐시

| 위치 (`backends/drama3/` 기준) | 처리 | 저장 |
|---|---|---|
| `codec/` · `prefix/prompt.py` | WAV를 FP32로 인코딩하고 대본 토큰과 음성 코드, EOS 결합 | `codec-v2/<key>.pt` |
| `prefix/extractor.py` | 코덱 해제 후 최대 16행씩 0~31층 실행. CPU는 `dense`, CUDA는 `kernel.expert_mode` | `prefix32/<hash>.pt`에 프레임과 EOS 직전까지의 BF16 상태 |
| `kernels/fitq2_decode.cuh` | 동봉한 FITQ2 디코더를 CPU와 CUDA 커널에서 사용 | — |
| `data/cache.py` | 두 경로가 캐시 키를 공유하고 파일별 해시 검증 | 각 파일의 `.sha256.json` |

## 3. 핵심 설계 경계와 최소 관측성

- **32층 분할 및 동결**: 0~31층 출력을 `prefix32`로 캐시해 24 GB GPU에서 32~39층과 Audio Tower만 공동 학습한다. MoE 라우터와 256개 개별 전문가는 동결한다([전문가 커널](expert_modes.md)).
- **캐시·어댑터 안정성**: `prefix32` 캐시 키에는 브리지 바이너리 해시가 들어가지 않는다. 추론 시 원본 가중치를 수정하지 않고 Audio Tower 병합과 32~39층 저랭크 오버레이를 적용한다.
- **최소 관측성 3원칙**:
  1. `pydantic` 검증으로 시작 전 오타·범위 오류를 즉시 차단하고, 병합된 `resolved-config.toml`을 출력 폴더에 저장한다.
  2. 실패 시 `[단계/부품]` 표기와 함께, Say-A 브리지 실패에는 `stderr` 끝부분을 함께 출력한다.
  3. 단계 경계 요약은 `stage-report.json`에 기록하고, 학습 중 NaN/Inf 발생 시 해당 `step`·배치 ID·항별 손실을 1줄 로그로 남기고 즉시 중단한다.

## 4. 자동 안전장치 스크립트 (`scripts/guards/`)

구조 개편과 후속 최적화에서 무회귀와 경계 규칙을 자동 검사한다.

| 스크립트 | 역할 | 사용 예 |
|---|---|---|
| `check_frozen.py` | 검증된 CUDA/Triton 커널과 `native/` 패치의 SHA-256 해시 불변 확인 | `python scripts/guards/check_frozen.py` |
| `check_boundaries.py` | `core/` → `backends/` 역참조, 순환 의존, 깨진 import AST 검사 | `python scripts/guards/check_boundaries.py` |
| `check_ownership.py` | 병렬 작업 시 변경 파일이 지정된 소유 범위를 벗어나지 않았는지 검사 | `python scripts/guards/check_ownership.py --worker <id>` |
| `check_local.py` | `ruff` + 불변·경계 검사 + Windows CPU 단위/계약 테스트 일괄 실행 | `python scripts/guards/check_local.py` |
| `check_b_parity.py` | Colab L4에서 두 경로의 토큰·코드·0~31층 출력 대조 | `python scripts/guards/check_b_parity.py --config train.example.toml` |
| `check_l4_report.py` | Colab L4 실행 JSON 결과를 [L4 최적화 리포트](reports/l4_v2_optimized.md) 기준치와 비교 판정 | `python scripts/guards/check_l4_report.py <result.json>` |
