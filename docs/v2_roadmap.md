# 개발 방향 v2 · 독립형 모듈 교체 플랫폼

[v1 개발 방향](v1_scope.md)은 FITQ 2.0 추론과 캐시 파이프라인을 빠르게 확보하기 위해 Say-A에 패치를 얹어 출발했다. v2의 최종 목표는 Say-A 외부 빌드에 종속되지 않는 **독립형 음성 LoRA 학습·추론 툴킷**(`sorryhyun/anima_lora`·Kohya 스타일의 프리셋·데이터셋·모니터링 UX 포함)이며, 신규 음성 모델·양자화·커널·학습 기법이 등장해도 코어를 재작성하지 않고 해당 모듈만 교체하는 구조다.

## 1. 배경과 v1의 결합 지점

v1은 고정한 Say-A 커밋(`4fe7f08`)에 4개 패치를 적용해 `build/drama_bridge`를 CMake로 빌드한다. 이로 인해 환경 구축과 확장이 아래 4개 지점에 결합되어 있다.

| 결합 지점 | v1 구현 의존 | 독립화 대상 |
|---|---|---|
| FITQ2 타일 복호화 | `fitq_weights.py`·`packed_cuda.py`가 Say-A 빌드 트리의 `fitq2_decode.cuh` 참조 | 자체 독립 FITQ2 디코더 모듈 |
| 앞 32층 상태 추출 | `cache`가 `drama_bridge prefix32`(`prefix.patch`) 프로세스 호출 | 자체 0~31층 추론·프리픽스 추출기 |
| Codec 인·디코딩 | WAV 인코딩(`encode`)과 파형 복원(`decode`)을 Say-A `Drama3Codec`에 위임 | 자체 CUDA/PyTorch Codec 백엔드 |
| 추론·오버레이 | `sample`/`clone`/`serve`/`joint_eval`이 `backbone-overlay.patch` 엔진에 의존 | 자체 추론·스트리밍 엔진(Say-A는 선택 백엔드) |

## 2. v2 목표 아키텍처

```mermaid
flowchart TD
  UX["UX / Preset Layer (VRAM 프리셋 · 데이터/태그 검수 · 모니터 · 비교 샘플링)"]
  CORE["Core Engine (데이터셋 · 캐시 규약 · 학습 루프 · 체크포인트 · adapter.safetensors)"]
  UX --> CORE
  CORE --> MOD["Model Adapter"]
  CORE --> QNT["Quantization Backend"]
  CORE --> KRN["Kernel & Opt Backend"]
  CORE --> TRM["Training Method & Optimizer"]
  CORE --> INF["Codec & Inference Backend"]
```

| 교체 축 | 인터페이스 경계 | 확장 예시 |
|---|---|---|
| Model / Architecture Adapter | 토크나이저, 프레임 정렬, 백본·오디오 타워 구조, 손실 정의 | Drama 3 외 신규 음성·TTS 모델 |
| Quantization / Weight Backend | 샤드 리더, 역양자화·압축 타일 디코더, 가중치 표현 | FITQ2, BF16, FP8, INT4/NF4, GGUF |
| Kernel & Optimization Backend | MoE 타일 GEMM, 선형/풀 어텐션, 활성화 압축, 버킷팅, 컴파일 | `fitq_matmul.cu`, Triton DeltaNet, 신규 CUDA/Triton 커널 |
| Training Method & Optimizer | 어댑터 파라미터 주입, 동결 정책, 옵티마이저, 캐싱 전략 | LoRA, DoRA, Prefix, Full · AdamW, Muon, 8-bit |
| Codec & Inference Backend | 오디오 인/디코더, 오버레이 적용, 배치·스트리밍 생성 | 자체 CUDA/PyTorch 엔진, 기존 Say-A 호환 브리지 |
| UX / Preset Layer | GPU별 기본 프리셋, 대본·태그 검수, 진행 모니터, epoch별 샘플 비교 | `anima_lora`·Kohya 스타일 단일 CLI/프리셋 워크플로 |

## 3. Say-A 독립 및 단계적 전환 로드맵

| 단계 | 목표 | 핵심 산출물 | 완료 기준 |
|---|---|---|---|
| Phase 1 · 포맷·코덱 자립 | 기존 FITQ2 학습을 깨지 않고 헤더·코덱 의존 제거 | 독립 FITQ2 디코더 + 자체 CUDA/PyTorch Codec 인·디코더 | Say-A 소스 트리 없이 `encode`와 `packed*` 커널 빌드·수치 일치 통과 |
| Phase 2 · 프리픽스·추론 자립 | `drama_bridge` 필수 의존 제거(선택적 호환 백엔드로 전환) | 자체 0~31층 프리픽스 추출기 + 자체 `sample`/`clone`/`serve` 엔진 | Say-A 미빌드 환경에서 `cache` → `verify` → `train` → `sample` 종단간 통과 |
| Phase 3 · 모듈 계약 개방 | 신규 모델·양자화·커널·학습 기법 플러그인화 | 5개 교체 축 레지스트리·인터페이스 고정 + 신규 백엔드 1종 PoC | 코어 루프 수정 없이 신규 포맷 또는 모델 1종 등록·학습·합성 재현 |
| Phase 4 · 툴킷 UX·프리셋 | `anima_lora`/Kohya 수준 작업 흐름 완성 | GPU VRAM 프리셋, 데이터·태그 검수, 실시간 모니터, epoch 비교 샘플러 | 프리셋 지정만으로 검수→학습→epoch별 비교 샘플링까지 일괄 실행 |

## 4. 설계 원칙 (결합·드리프트 방지)

- **표준 아티팩트 경계**: 학습과 추론 사이의 계약은 메타데이터를 포함한 `adapter.safetensors`와 버전 명시 캐시로 제한한다.
- **코어-백엔드 분리**: 학습 루프·체크포인트·스케줄러는 특정 양자화 포맷, 커스텀 커널, 모델 내부 구현에 직접 의존하지 않는다.
- **수치·성능 게이트**: 새 백엔드나 커널은 `verify` 수치 상한(L2/KL)을 지키고 로컬 실측 기록(`local/results/baselines.csv`, Git 제외)과의 성능 비교를 통과해야 한다.
- **권리·구현 경계 분리**: Say-A 등 외부 파생 코드와 자체 독립 구현을 디렉터리와 [출처 고지](../CREDITS.md)에서 명확히 분리해 유지한다.

## 5. 단계별 검문·카나리아 및 자동화 검증

모듈 교체와 자동화 스크립트 운용 시 실패 지점을 즉시 특정할 수 있도록 파이프라인 각 경계에 고정 검문(Stage Gate)을 둔다.

| 검문 단계 | 점검 대상 | 실패 검출 기준 |
|---|---|---|
| 데이터 품질 게이트 | 전처리 직후 오디오·대본 | 파일 형식 오류 외에 클리핑, 무음 과다, 숨소리·잡음 이상치 분리 |
| 모듈 계약 테스트 (Contract Test) | Model · Quantization · Kernel · Codec 백엔드 | 입출력 shape·dtype, 허용 오차(L2/KL), VRAM·속도 회귀 상한 검증 |
| 학습·캐시 상태 게이트 | `cache` · `verify` · `train` | 해시·프레임 정렬 무결성, 1-step 저장/재로드 일치, NaN/Inf 즉시 중단 |
| 카나리아 회귀 검문 (Canary Set) | 학습 완료·커널 패치·모델 교체 후 고정 대사 세트 | 길이 폭주/조기 끊김, 클리핑, 화자 유사도, 발음 정확도(ASR), 클론 보존 여부 수치 비교 |

- **표준 단계 리포트**: 각 단계는 공통 스키마의 JSON 요약(`stage-report.json`)과 원인별 종료 코드를 출력해 상위 스크립트가 실패 단계를 즉시 특정하고 중단 지점부터 재개할 수 있게 한다.
- **회귀 기준 관리**: 성능·메모리·카나리아 기준표는 로컬 실측 기록(`local/results/`, Git 제외)과 연동해 패치 전후를 자동 비교한다.
