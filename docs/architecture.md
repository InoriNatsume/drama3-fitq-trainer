# 아키텍처 개요

Drama 3의 앞부분(Audio Codec + Backbone 0~31층)을 사전 캐시로 고정하고, 뒷부분(Backbone 32~39층 + Audio Tower 13층)에 어댑터를 공동 학습한다. [개발 방향](direction.md)에 따라 **4개 계층과 4개 확장 슬롯**으로 구성한다.

```mermaid
flowchart LR
  CLI["cli.py (run + 개별 명령)"] --> CFG["config/ (pydantic v2 · extends · stage-report)"]
  CLI --> CORE["core/ (pipeline · loop · 4개 확장 슬롯 · benchmark)"]
  CORE --> BE["backends/drama3/ (codec · prefix · model · kernels · data)"]
  BE -.->|추론·검증| BRIDGE["C++ 추론 브리지 (native/)"]
```

## 1. 4계층 디렉터리 구조

| 구역 | 위치 | 역할 | 의존 규칙 |
|---|---|---|---|
| **설정 · 리포트 규약** | `src/drama_trainer/config/` | `pydantic` v2 TOML 스키마(`schema_version = 2` + v1 변환), `extends` 로더, `resolved-config.toml`, `stage-report.json` | 내부 모듈 미참조 |
| **코어 엔진 · 슬롯 계약** | `src/drama_trainer/core/` | `run` 파이프라인 오케스트레이터, 학습 루프, 4개 확장 슬롯 `Protocol`·레지스트리, 기본 어댑터/옵티마이저/훅, GPU 계측·벤치마크·`replay` | `config/`만 참조 (`backends/` import 금지) |
| **Drama 3 전용 백엔드** | `src/drama_trainer/backends/drama3/` | `codec/`(PyTorch Modded-DAC), `prefix/`(토크나이저·0~31층 스트리밍), `model/`(32~39층·Audio Tower·공동 손실), `kernels/`(FITQ2 디코더·CUDA·Triton), `data/`(CSV/WAV·캐시), `say_a/`(추론·`verify` 선택 백엔드) | `core/`·`config/` 참조 (`backends → core → config`) |
| **CLI · 프리셋 · 가드** | `cli.py` · `presets/` · `scripts/guards/` | 단일 `run --config` 및 개별 명령, 일반 TOML 프리셋, 자동 검증 스크립트 | 진입점 및 검증 도구 |

## 2. 4개 확장 슬롯 (`typing.Protocol` + 경량 레지스트리)

새 학습 기법이나 커널을 실험할 때 코어 학습 루프를 수정하지 않고 슬롯 구현 추가 + TOML 전환만으로 A/B 비교한다.

| 슬롯 | 계약 위치 | 기본 연결 구현 | 확장 대상 |
|---|---|---|---|
| **Adapter** | `core/contracts.py` | FP32 LoRA (`adapter.safetensors` 메타데이터 규약) | DoRA, HydraLoRA, SVD 초기화 등 |
| **Optimizer & Scheduler** | `core/contracts.py` | fused AdamW · `torch.optim.Muon` · `cosine`/`constant` | 신규 옵티마이저, EMA, WSD 등 |
| **Train Hook** | `core/contracts.py` | gradient 계측·채취 훅 (`gradient_capture`) | 숨소리 `masked loss`, 클론 보존 정규화, 커스텀 로깅 |
| **Model / Inference Backend** | `core/contracts.py` | Drama 3 FITQ (내장 캐시·학습 + `native/` C++ 추론 브리지) | 신규 전용 커널, 대체 백엔드 |

## 3. 32층 분할 학습 파이프라인

| 단계 | 담당 모듈 (`backends/drama3/` 기준) | 처리 및 출력 |
|---|---|---|
| **오디오 인코딩 · 프롬프트** | `codec/` · `prefix/prompt.py` | WAV를 44.1 kHz FP32 Modded-DAC으로 인코딩하고 대본 토큰·화자 태그·EOS를 결합해 `codec-v2/<key>.pt` 저장 |
| **0~31층 상태 추출** | `prefix/extractor.py` · `kernels/fitq2_decode.cuh` | 코덱 해제 후 0~31층을 레이어 스트리밍 실행(CUDA: 길이 정렬 `chunk_size=128` + `kernel.expert_mode`, CPU: `dense`). EOS 직전 BF16 상태를 `prefix32/<hash>.pt` 저장 |
| **32~39층 + Audio Tower 학습** | `model/` · `kernels/` · `core/loop.py` | 32~39층 Attention·Shared MLP와 Audio Tower에 어댑터 공동 학습. MoE 라우터와 256개 전문가는 동결([전문가 커널](expert_modes.md)) |
| **추론 · 내보내기** | `say_a/` (`native/` C++ 브리지) | 원본 가중치 무변경 유지. Audio Tower 병합 + 32~39층 저랭크 오버레이 적용 |

## 4. 자동 검증 스크립트 (`scripts/guards/`)

| 스크립트 | 역할 | 사용 예 |
|---|---|---|
| `check_local.py` | `ruff` + 불변 해시 + 경계 AST + Windows CPU 테스트 일괄 게이트 | `python scripts/guards/check_local.py` |
| `check_boundaries.py` | `config/`·`core/` 단방향 의존, 순환 의존, 깨진 import AST 검사 | `python scripts/guards/check_boundaries.py` |
| `check_frozen.py` | 검증된 CUDA/Triton 커널 및 네이티브 패치 SHA-256 해시 잠금 확인 | `python scripts/guards/check_frozen.py` |
| `check_ownership.py` | 병렬 작업 시 변경 파일의 허용 소유 범위 검사 | `python scripts/guards/check_ownership.py --worker <id>` |
| `check_l4_report.py` | Colab L4 실행 JSON 결과를 기준치(`baseline_l4.json`)와 자동 비교 판정 | `python scripts/guards/check_l4_report.py <result.json>` |
| `check_b_parity.py` | 자체 코덱·토크나이저·0~31층 출력을 기준선과 1:1 수치 대조(L4용) | `python scripts/guards/check_b_parity.py --config <toml>` |
