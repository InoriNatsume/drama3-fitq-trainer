# Track B-1~B-3 · Colab L4 1:1 수치 대조 및 Say-A 독립 학습 검증 리포트

- **검증 대상 커밋**: `16dbe35` (`Implement standalone FITQ2 decoder, PyTorch Audio Codec, and 0-31 prefix extractor (Track B1-B3)`)
- **실행 환경**: Google Colab L4 (`23,034 MiB`, SM 8.9), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0
- **기반 모델**: `applepines/drama3-fitq2-4.00bpw` (`d614e6301fe083c6f68bca4f4562f386755e03f1`), 대조 기준 Say-A 고정 커밋 `4fe7f08`

## 1. Say-A 미빌드 및 전체 CUDA 테스트

| 항목 | 결과 | 비고 |
|---|---|---|
| Say-A 미빌드 상태 CUDA+단위 `pytest` | **88 passed, 4 skipped** (18.94s) | `fitq_weights` · `expert_modes` · `codec` · `prefix` · `native_cache` 전부 통과 |
| Say-A 빌드 후 전체 CUDA `pytest` | **202 passed, 1 skipped, 28 subtests** (58.97s) | 실패 0건 |

## 2. `check_b_parity.py` · Say-A vs 자체 구현 1:1 대조 (`rc=0`, 99.6s)

실제 일본어 발화 3건(6.18s · 5.94s · 3.70s)을 20 GB FITQ2 모델에서 Say-A 브리지와 자체 구현(B-1·B-2·B-3)으로 각각 통과시켜 비교했다.

| CSV 행 | Prompt 토큰 일치 | Codec `q₀` 일치 | Codec `q₁~q₉` 일치 | Decode WAV | `prefix32` isolated L2 / cosine | `prefix32` end-to-end L2 / cosine | 판정 |
|---:|---:|---:|---:|:---:|---:|---:|:---:|
| 2 | **100.00%** | **100.00%** | **100.00%** | 272,384 OK | **0.010803** / ~1.000 | **0.010803** / ~1.000 | **PASS** |
| 3 | **100.00%** | **100.00%** | **100.00%** | 262,144 OK | **0.010621** / ~1.000 | **0.010621** / ~1.000 | **PASS** |
| 4 | **100.00%** | **100.00%** | **100.00%** | 163,840 OK | **0.006951** / ~1.000 | **0.006951** / ~1.000 | **PASS** |

- 허용 기준: `prompt_exact == 100%`, `isolated L2 ≤ 0.05`, `cosine ≥ 0.995`
- Prompt와 Codec `q₀~q₉`가 전 프레임 **100.00% 완전 일치**해 `isolated`와 `end-to-end` 오차가 완전히 동일했다.

## 3. Say-A 없는 종단간 학습 (`drama-trainer run --bridge /nonexistent/drama_bridge`)

| 항목 | 결과 |
|---|---|
| 실행 명령 | `drama-trainer run --config b_parity.toml --bridge /nonexistent/drama_bridge --non-interactive --json` |
| 결과 (`rc=0`, 217.1s) | `doctor: done` → `validate: done` → `cache: done` → `train: done` (`step 1/1 loss 8.271565, semantic 4.070250, codebook 4.201316`) → `export: done` |
| 산출물 | `resolved-config.toml` · `stage-report.json` · LoRA 어댑터 및 병합 오버레이 생성 확인 |
