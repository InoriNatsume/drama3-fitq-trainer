# v3 구조 개편 · Colab L4 최종 검증 리포트

- **검증 대상 커밋**: `d71a480` (`Refactor to 4-layer trainer architecture with pydantic TOML, run pipeline, and guard scripts`)
- **실행 환경**: Google Colab L4 (`23,034 MiB`, SM 8.9), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0
- **기반 모델**: `applepines/drama3-fitq2-4.00bpw` (`d614e6301fe083c6f68bca4f4562f386755e03f1`), Say-A 고정 커밋 `4fe7f08`
- **검증 데이터**: 일본어 실발화 기반 16건(1.5s~13.1s, `mean` 구간 ~3.7s 8건, `longest` 350~116 프레임)

## 1. 일괄 파이프라인 (`drama-trainer run --config`) 검증

`presets/l4-joint-packed64.toml`을 `extends`로 상속한 `schema_version = 2` TOML로 7단계(`doctor → validate → cache → verify → train → sample → export`)를 단일 실행했다.

| 항목 | 결과 | 비고 |
|---|---|---|
| `drama-trainer run` (7단계 일괄) | **PASS (`rc=0`, 410.5s)** | 7개 단계 전부 `done`, `resolved-config.toml` · `stage-report.json` 생성 |
| 동일 명령 재실행 (재개 스킵) | **PASS (`rc=0`, 0.31s)** | 완료된 7개 단계 전부 `fingerprint` 일치로 즉시 스킵 |

## 2. `check_l4_report.py` 자동 회귀 판정 결과 (`exit=0`, 33/33 PASS)

기준선은 [L4 최적화 리포트](../l4_v2_optimized.md)와 `scripts/guards/baseline_l4.json`을 사용했다.

| 항목 | 실측값 | 허용 기준 | 판정 |
|---|---:|---:|:---:|
| `pytest` (CUDA · 네이티브 · 계약 전체) | **134 passed, 0 failed, 28 subtests** | ≥ 83 passed, 0 failed, ≥ 28 subtests | **PASS** |
| `verify` · Backbone `semantic` | L2 **0.01110** · KL **0.00169** | L2 ≤ 0.05 · KL ≤ 0.05 | **PASS** |
| `verify` · Audio Tower `codebook` (`q1~q9` 포함) | L2 **0.00477** · KL **0.00095** | L2 ≤ 0.025 · KL ≤ 0.02 | **PASS** |
| `verify` · 1스텝 저장·재로드 (`reload_equal`) | **`True`** | `True` | **PASS** |
| `packed64` · `longest` (`ckpt=False`, `bucket=False`, `mb=[4, 4]`) | **1,122.1 ms** · **16.68 GiB** | ≤ 1,499.6 ms · ≤ 17.47 GiB | **PASS** |
| `packed64` · `mean` (`ckpt=False`, `bucket=True`, `mb=[8]`) | **507.8 ms** · **13.69 GiB** | ≤ 522.6 ms · ≤ 13.82 GiB | **PASS** |
| 추론 LoRA 오버헤드 · `sample` (warm 5문장, CUDA 코덱) | **+0.33%** (`534.0` → `535.8 ms/s`, 1.87×) | ≤ +2.09% | **PASS** |
| 추론 LoRA 오버헤드 · `serve` (warm 5문장, CUDA 코덱) | **+0.33%** (`548.7` → `550.5 ms/s`, 1.82×) | ≤ +1.84% | **PASS** |

*참고: `longest`/`mean` 벤치마크는 16건 검증 세트(길이 `350..116` / `113..117`)에서 측정했으며, 기존 3,790건 데이터셋과 분포 차이를 감안하더라도 동일 프레임 대역에서 회귀가 없음을 확인했다.*
