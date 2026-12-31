# L4 실측 리포트 (v2 · 현재 최적화 구현)

## 이 문서의 목적

현재 저장소에 구현된 커스텀 CUDA·Triton 커널, 길이 버킷팅, 추론 오버레이 최적화가 **① 원본 추론 엔진과 수치적으로 어긋나지 않는지 검증하고, ② NVIDIA L4(24 GB) 1장에서의 실제 학습·추론 속도와 VRAM을 기록한 보고서**다.

- **측정 환경**: NVIDIA L4 (23,034 MiB, SM 8.9), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0
- **공통 학습 측정 조건**: `batch=8`, `rank=16`, `accumulation=1`, `max_padded_tokens=1536`, `seed=42` (`repeat` 평균, `1 GiB = 1024^3`)
- **근거 자료**: [raw 실측 파일](l4_v2_optimized/raw/) · [당시 코드 스냅샷](l4_v2_optimized/code/)

## 1. 이 버전의 구현 구성

- **커스텀 CUDA 커널 (`fitq_matmul.cu`)**: FITQ 2.0 압축 바이트에서 직접 복호화·WMMA 행렬곱(`packed16/32/64`), 워프 셔플 128원소 FWHT + A8 STE + SwiGLU 융합
- **Backbone · Audio Tower**: Triton 3.8 32-token 청크 DeltaNet, `wqkv`/`w13` 융합 Audio Tower, GQA · RoPE 캐시
- **학습 루프 · 추론**: `length_bucketing`, `fused` AdamW, 비동기 프리페치, opt-in `compile_model`, Say-A 융합 유지 LoRA 오버레이 및 `serve` CUDA 스트리밍

## 2. 정확성 검증 (왜 검증하고 무엇을 확인했나)

이 프로젝트는 **학습을 PyTorch + 커스텀 CUDA/Triton 커널로 수행하고, 추론은 Say-A C++ 엔진에서 실행**한다. 두 경로의 계산이 어긋나거나 LoRA 저장·재로드 과정에서 값이 달라지면, 학습된 어댑터가 추론 시 깨진 음성을 내게 된다. 이를 막기 위해 두 단계로 정확성을 검증했다.

### 2-1. 커널 · 모듈 단위 테스트 (`pytest`)
- **검사 내용**: 15종 FITQ 2.0 타일 복호화, 압축 타일 WMMA 순전파·역전파, 워프 FWHT/SwiGLU/STE 미분, Triton DeltaNet 청크 연산, Audio Tower 가중치 융합 일치, 체크포인트 저장·재개, 네이티브 어댑터 오버레이 로딩.
- **결과**: 네이티브 브리지 5개 타깃 빌드 통과 후 L4 CUDA 전체 테스트 **83 passed, 28 subtests passed** (38.80s, 실패 0건).

### 2-2. 학습기 ↔ 원본 추론 엔진 출력 일치 검증 (`drama-trainer verify`)
- **검사 내용**: 동일한 첫 발화를 PyTorch 학습 모델(`packed64`)과 Say-A 원본 엔진에 각각 통과시켜 출력 로짓 오차(상대 L2·KL 발산)가 허용 상한 이내인지 확인한다. 이어서 임시 1스텝 LoRA 업데이트 후 저장·재로드 결과가 완전히 같은지(`reload_equal`), Say-A 추론 엔진이 병합된 Audio Tower와 Backbone LoRA를 누락 없이 읽는지 확인한다.
- **결과 (`packed64`)**:

| 검사 항목 | 허용 상한 | 실측값 | 판정 |
|---|---:|---:|:---:|
| Backbone `q₀` + EOS 로짓 (`semantic`) | L2 ≤ 0.05 · KL ≤ 0.05 | L2 **0.01255** · KL **0.00202** (Top-1 96.9%) | 통과 |
| Audio Tower `q₁~q₉` 로짓 (`codebook`) | L2 ≤ 0.025 · KL ≤ 0.02 | L2 **0.00437** · KL **0.00084** (Top-1 95.3%) | 통과 |
| 1스텝 갱신 · 저장 · 재로드 일치 (`reload_equal`) | `True` | **`True`** (Backbone 50쌍 · Tower 117개 반영, peak `7.64 GiB`) | 통과 |

## 3. 학습 스텝 속도 · VRAM 실측

단일 최장 배치(`longest`), 패딩이 큰 혼합 배치(`mixed`), 그리고 전체 데이터셋(3,790건)에 `length_bucketing=True`를 켠 실전 배치(`bucket=True`)에서 측정했다.

| 조건 | `ckpt` | `compile` | ms/step | 처리량 (row/s) | Peak Alloc | Device VRAM | 비고 |
|---|:---:|:---:|---:|---:|---:|---:|---|
| `dense` · `longest` | `True` | `False` | 3,198.5 | 2.50 | 17.00 GiB | 17.77 GiB | BF16 전개 기준 |
| `packed16` · `longest` | `True` | `False` | 2,190.5 | 3.65 | 7.74 GiB | 8.36 GiB | 16행 타일 |
| `packed64` · `longest` | `True` | `False` | 2,083.3 | 3.84 | 7.74 GiB | 8.36 GiB | 최소 VRAM 모드 |
| `packed64` · `longest` | `False` | `False` | 1,499.6 | 5.33 | 16.77 GiB | 17.47 GiB | `ckpt` 해제 가속 |
| `packed64` · `longest` | `False` | `True` | 1,192.5 | 6.71 | 14.47 GiB | 15.21 GiB | 첫 스텝 컴파일 113.9s |
| `packed64` · `mixed` | `True` | `False` | 1,461.5 | 5.47 | 7.64 GiB | 8.07 GiB | 버킷 미적용 (`pad=1,093`) |
| `packed64` · `mixed` | `False` | `False` | 1,034.4 | 7.73 | 15.04 GiB | 15.65 GiB | 버킷 미적용 (`pad=1,093`) |
| `packed64` · `mean` (`bucket=True`, 전체) | `False` | `False` | **522.6** | **15.31** | 13.23 GiB | 13.82 GiB | `pad=0`, `mb=[8]` |
| `packed64` · `mixed` (`bucket=True`, 전체) | `False` | `False` | **1,422.3** | **5.62** | 15.81 GiB | 18.16 GiB | 최악 버킷 `pad=31` |

## 4. 본 학습 실측 (단일 화자 ~4시간 데이터셋, 3,790건)

`packed64` + `gradient_checkpointing=False` + `length_bucketing=True` + `compile_model=False` (`adamw`, `lr=4e-5`) 설정으로 1 epoch 및 4 epoch을 완주한 실측이다.

| 실행 | 스텝 수 | 총 소요 시간 | 평균 스텝 | `mb=8` 비율 | Loss 추이 |
|---|---:|---:|---:|---:|---|
| 1 epoch 단독 완주 | 474 | **5분 12초** (312.3s) | **658.9 ms** | 88.2% (평균 패딩 6.0행) | 초반 50 `9.379` → 후반 50 `8.402` (최종 `7.587`) |
| 4 epoch 확장 실행 | 1,896 | **18분 19초** (1,099.0s) | **579.7 ms** | — | Epoch 평균: E1 `8.652` → E2 `8.263` → E3 `8.178` → E4 `8.139` |

## 5. 추론 속도 실측 (LoRA 적용 오버헤드 확인)

워밍업 1회 후 동일 5문장(총 ~29~33초 분량)을 `DRAMA_CODEC_DEVICE=cuda`로 생성해, 순정 Say-A와 LoRA 적용 추론의 속도 차이를 비교했다. (생성 + CUDA 코덱 디코드 + 저장 합산 wall time 기준)

| 모드 | 대상 | 초당 소요 (`ms/s`) | 실시간 배속 | 평균 TTFA | LoRA 오버헤드 |
|---|---|---:|---:|---:|---:|
| `sample` (일괄) | 순정 Say-A | 517.2 | 1.93× | — | 기준 |
| `sample` (일괄) | LoRA 적용 | 528.0 | 1.89× | — | **+2.09%** |
| `serve` (스트리밍) | 순정 Say-A | 532.0 | 1.88× | 304.2 ms | 기준 |
| `serve` (스트리밍) | LoRA 적용 | 541.8 | 1.85× | 309.8 ms | **+1.84%** (+5.6 ms) |
| `clone` (4.45s ref, warm) | 순정 / LoRA | 593.1 / 590.1 | 1.69× | — | ~0% |

- **L4 운용 주의**: `DRAMA_CODEC_DEVICE=auto` 기본값은 모델 로드 후 남은 VRAM(~2.5~3.5 GB)이 Say-A의 `5,200 MiB` 임계치에 못 미쳐 CPU 코덱으로 폴백되며 ~7,600 ms/s로 느려진다. L4에서 `sample`/`clone` 실행 시 `DRAMA_CODEC_DEVICE=cuda`를 지정해야 한다(`serve` 모드는 CUDA 고정).
