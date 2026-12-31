# L4 실측 리포트 (v1 · 초기 구현 기준선)

## 이 문서의 목적

Drama 3 Backbone 마지막 8층과 Audio Tower 공동 LoRA 학습을 PyTorch 기본 연산(`dense` BF16 전개)과 초기 압축 커널 프로토타입으로 처음 구현했을 때, **NVIDIA L4(24 GB) 1장에서 학습이 실제로 수렴하는지 확인하고 병목 지점을 파악한 기준선 실측 기록**이다.

- **측정 환경**: NVIDIA L4 (23,034 MiB, SM 8.9), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0
- **공통 학습 측정 조건**: `batch=8`, `rank=16`, `accumulation=1`, `max_padded_tokens=1536`, `seed=42` (`1 GiB = 1024^3`)
- **근거 자료**: [raw 실측 파일](l4_v1_baseline/raw/) · [당시 코드 스냅샷](l4_v1_baseline/code/)

## 1. 이 버전의 구현 구성

- **MoE 전문가 연산**: 256개 동결 전문가를 BF16으로 전개해 최다 배정 전문가 크기로 0-padding `torch.bmm` 실행(`dense`), 또는 초기 16×16 타일 커널(`packed16`/`packed64`) 사용
- **회전 양자화 · 어텐션 · 루프**: FP32 밀집 행렬곱(`SGEMM`) FWHT, Python 청크 루프 DeltaNet, 분할된 Audio Tower 선형 투영, 길이 무관 랜덤 셔플, 비융합 AdamW

## 2. 학습 스텝 속도 · VRAM 실측

평균 길이(`mean`), 패딩이 가장 큰 혼합 배치(`mixed`), 최장 발화 배치(`longest`) 3종에서 1스텝 처리 시간과 GPU 메모리를 측정했다. (`repeat` 단계 평균, 단 `no-ckpt`는 단일 `first` 스텝)

| 모드 · 배치 | `gradient_checkpointing` | ms/step | 처리량 (row/s) | Peak Alloc | Device VRAM |
|---|:---:|---:|---:|---:|---:|
| `dense` · `mean` | `True` | 1,372.9 | 5.83 | 16.57 GiB | 16.93 GiB |
| `dense` · `mixed` | `True` | 3,326.7 | 2.40 | 17.22 GiB | 17.61 GiB |
| `dense` · `longest` | `True` | 4,282.9 | 1.87 | 17.47 GiB | 17.87 GiB |
| `packed16` · `mixed` | `True` | 2,260.4 | 3.54 | 7.76 GiB | 8.16 GiB |
| `packed16` · `longest` | `True` | 4,083.9 | 1.96 | 8.18 GiB | 8.64 GiB |
| `packed64` · `mixed` | `True` | 2,374.6 | 3.37 | 7.76 GiB | 8.16 GiB |
| `packed64` · `longest` | `True` | 4,103.0 | 1.95 | 8.18 GiB | 8.64 GiB |
| `packed64` · `longest` | `False` | 2,809.7 | 2.85 | 19.17 GiB | 19.96 GiB |

## 3. 1 Epoch 본 학습 실측

단일 화자 약 4시간 데이터셋(3,903건, 488 스텝)을 `dense` + `gradient_checkpointing=True`로 1 epoch 학습한 결과다.

| 항목 | 실측값 |
|---|---|
| 총 소요 시간 / 스텝당 평균 | **19분 29초** (1,169초) / **2,400 ms/step** |
| `micro_batch=8` 무분할 처리 비율 | 197 / 488 스텝 (40.4%, 나머지 291 스텝은 2분할) |
| PyTorch 최대 할당 메모리 | 17.66 GiB |
| 합산 Loss (초반 50스텝 → 후반 50스텝) | 9.317 → 8.374 |

## 4. 추론 속도 기준선

Say-A 엔진에서 참조 음성 없이 2개 문장을 생성할 때의 순수 생성 시간(`generation_ms`)과 코덱 디코드 시간(`decode_ms`) 실측이다.

| 대상 | 문장 | 생성 오디오 | Generation | Codec Decode | 초당 생성 (`ms/s`) |
|---|---|---:|---:|---:|---:|
| 순정 모델 (`base`) | prompt 2 / 3 | 4.37s / 3.53s | 2,175.9 ms / 1,819.4 ms | 85.9 ms / 69.1 ms | 498.5 / 515.5 |
| LoRA 적용 (`adapter`) | prompt 2 / 3 | 6.27s / 4.23s | 3,083.7 ms / 2,191.0 ms | 124.8 ms / 84.2 ms | 491.9 / 518.5 |

## 5. 확인된 주요 병목 (최적화 버전으로 넘어간 이유)

- `dense` 모드는 동결 전문가 BF16 전개(12 GiB)와 0-padding `bmm` 낭비로 `checkpointing`이 강제되고 최장 배치 4.28초가 걸렸다.
- 초기 `packed` 커널은 VRAM을 절반(8.64 GiB)으로 줄였지만 타일 설계와 비융합 회전 연산 한계로 최장 배치 속도가 `dense` 대비 ~4% 개선에 그쳤다.
- 길이 무관 랜덤 셔플로 혼합 배치 패딩이 1,093행까지 발생했다.
