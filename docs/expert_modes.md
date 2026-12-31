# 전문가 연산과 CUDA 커널

Backbone 32~39층 MoE(`expert_mode`) 선택 기준과 검증 진입점이다. 전체 구조는 [아키텍처 개요](architecture.md)를 참고한다.

## `training.expert_mode` 선택

| 모드 | 처리 행 | 가중치 저장 | 연산 경로 | 용도 |
|---|---|---|---|---|
| `dense` (기본) | 전체 행 | BF16 상주 | `torch.bmm` | 기준선 대조 |
| `compact` | 유효 행 | BF16 상주 | CUDA `F.grouped_mm` | BF16 유지 + 패딩 제거 |
| `packed16` / `packed32` / `packed64` | 유효 행 | FITQ 2.0 압축 바이트 | [fitq_matmul.cu](../src/drama_trainer/backends/drama3/kernels/fitq_matmul.cu) WMMA (16·32·64행 타일) | 24 GB GPU VRAM 절감 · 고속 학습 |

## 요구사항 · 검증

- 요구사항: BF16 Tensor Core (`SM 8.0` 이상), 구현 파일은 [packed_cuda.py](../src/drama_trainer/backends/drama3/kernels/packed_cuda.py) · [fitq_matmul.cu](../src/drama_trainer/backends/drama3/kernels/fitq_matmul.cu) · [fitq_weights.py](../src/drama_trainer/backends/drama3/kernels/fitq_weights.py)
- 모드 변경 시 기존 `prefix32/` 캐시는 재사용하고 출력 폴더만 분리한다.
- 커널·라우팅·미분 계약 검증:
  ```bash
  pytest -q tests/test_expert_modes.py tests/test_fitq_weights.py
  ```
