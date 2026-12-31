# L4 실측 03 · 4계층 구조 및 내장 파이프라인

4계층 구조(`config/` · `core/` · `backends/drama3/` · `cli.py`), 단일 실행(`run --config`), 내장 FITQ2 디코더 · PyTorch Audio Codec · 토크나이저 · 0~31층 추출기를 적용한 현재 코드베이스(`d71a480` → `16dbe35` → `02b8735`)의 Google Colab L4 실측 보고서다.

- **측정 환경**: NVIDIA L4 (`23,034 MiB`, SM 8.9), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0
- **기반 모델**: `applepines/drama3-fitq2-4.00bpw` (`d614e6301fe083c6f68bca4f4562f386755e03f1`)

## 1. 테스트 및 정확성 검증

| 검사 항목 | 실측값 | 허용 기준 | 판정 |
|---|---:|---:|:---:|
| 핵심 모듈 CUDA·단위 `pytest` | **88 passed, 4 skipped** (18.94s) | 실패 0 | **PASS** |
| 저장소 전체 CUDA `pytest` | **202 passed, 1 skipped, 28 subtests** (58.97s) | ≥ 83 passed, ≥ 28 subtests | **PASS** |
| `verify` · Backbone `semantic` (`packed64`) | L2 **0.01110** · KL **0.00169** | L2 ≤ 0.05 · KL ≤ 0.05 | **PASS** |
| `verify` · Audio Tower `codebook` (`q₁~q₉` 포함) | L2 **0.00477** · KL **0.00095** | L2 ≤ 0.025 · KL ≤ 0.02 | **PASS** |
| `verify` · 1스텝 갱신·저장·재로드 (`reload_equal`) | **`True`** | `True` | **PASS** |
| 내장 파이프라인 수치 대조 (`check_b_parity.py`, 3발화) | Prompt **100.00%** · Codec `q₀~q₉` **100.00%** · `prefix32` L2 **0.00695~0.01080** (cos ~1.000) | Prompt 100%, L2 ≤ 0.05, cos ≥ 0.995 | **PASS** |
| `drama-trainer run --config` (7단계 일괄 · 재개) | 7/7 `done` (`rc=0`, 410.5s) · 재실행 스킵 **0.31s** | `resolved-config.toml` · `stage-report.json` 생성 | **PASS** |

## 2. 단일 배치 벤치마크 및 추론 오버헤드 (`packed64`, `ckpt=False`)

| 항목 | 실측값 | 기준 상한 ([L4 실측 02](l4_02_kernel_opt.md)) | 판정 |
|---|---:|---:|:---:|
| `packed64` · `longest` (`bucket=False`, `mb=[4, 4]`) | **1,122.1 ms** · **16.68 GiB** | ≤ 1,499.6 ms · ≤ 17.47 GiB | **PASS** |
| `packed64` · `mean` (`bucket=True`, `mb=[8]`) | **507.8 ms** · **13.69 GiB** | ≤ 522.6 ms · ≤ 13.82 GiB | **PASS** |
| 추론 LoRA 오버헤드 · `sample` (warm 5문장, CUDA 코덱) | **+0.33%** (`534.0` → `535.8 ms/s`, **1.87×**) | ≤ +2.09% | **PASS** |
| 추론 LoRA 오버헤드 · `serve` (warm 5문장, CUDA 코덱) | **+0.33%** (`548.7` → `550.5 ms/s`, **1.82×**) | ≤ +1.84% | **PASS** |

## 3. 본 학습 단계별 실측 (단일 화자 3,790건 · ~4시간, 4 Epoch)

`presets/l4-joint-packed64.toml` 기반 (`batch=8`, `rank=16`, `packed64`, `ckpt=False`, `length_bucketing=True`, `adamw(fused=True, lr=4e-5, cosine, warmup=50, min_lr_ratio=0.1)`).

| 단계 | 소요 시간 | 처리량 · 수치 | Peak Alloc / Device VRAM |
|---|---:|---:|---:|
| `doctor` · `dataset validate` | 2.75s · 4.42s | 3,790건 · 오류 0 | — |
| **Codec 인코딩** (`Drama3Codec`, 3,761 고유 행) | **6분 15초** (375.3s) | **10.0 utt/s** | 2.16 GiB / 8.08 GiB |
| **0~31층 Prefix 추출** (`packed64`, `chunk=128`) | **6분 48초** (408.0s) | **9.22 utt/s** | 2.23 GiB / 4.09 GiB |
| **캐시 합계** | **13분 03초** (783.3s) | 3,761 고유 행 | — |
| **4 Epoch 본 학습** (1,896 스텝) | **17분 35초** (1,054.5s) | **556.2 ms/step** | 17.08 GiB alloc |
| **비교 샘플링** (`base` · E1~E4 각 7문장, 35 WAV) | 각 34.2~40.2s *(로드 포함)* | 35.6~42.7s 음성 생성 | CUDA 코덱 |
| **E4 `export`** (BF16 병합 오버레이) | **7.88s** | 1,827.3 MiB | CPU |

### Epoch별 학습 추이

| Epoch | 스텝 | 소요 시간 | 평균 스텝 | `mb=8` 비율 (평균 패딩) | 총 Loss | `semantic` | `codebook` | Peak Alloc |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E1** | 474 | 4분 25초 | 559.4 ms | 88.2% (6.0행) | **8.6538** | 3.8111 | 4.8427 | 17.08 GiB |
| **E2** | 474 | 4분 23초 | 554.7 ms | 88.0% (6.1행) | **8.2657** | 3.5555 | 4.7103 | 17.08 GiB |
| **E3** | 474 | 4분 23초 | 554.4 ms | 88.0% (6.2행) | **8.1808** | 3.5069 | 4.6740 | 17.08 GiB |
| **E4** | 474 | 4분 24초 | 556.2 ms | 88.0% (6.0행) | **8.1422** | 3.4862 | 4.6560 | 17.08 GiB |
| **전체** | **1,896** | **17분 35초** | **556.2 ms** | — | 초반50 `9.3778` → 후반50 `8.1280` (최종 `7.1928`) | — | — | **17.08 GiB** |
