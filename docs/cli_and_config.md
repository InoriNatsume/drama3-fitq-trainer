# CLI와 설정 규약

```mermaid
flowchart LR
  D[doctor] --> V[dataset validate]
  V --> C[cache]
  C --> Q[verify]
  Q --> B[benchmark]
  B --> T[train]
  T --> S[sample]
  T --> E[export]
  T --> R[resume]
  T --> U[status]
  T -->|gradient 저장 시| P[replay]
```

[지원 명령](../src/drama_trainer/cli.py#L32)은 [Colab 실행 절차](colab_quickstart.md)와 함께 사용한다. 모든 명령에 `--config`가 필요하다. 상대 경로는 실행 디렉터리를 기준으로 해석한다. 공통 옵션 `--audio-dir`와 `--metadata`가 TOML의 입력 경로보다 우선한다.

## 명령과 선택 옵션

| 명령 | 용도와 주요 옵션 |
|---|---|
| `doctor` · `dataset validate` | 실행 환경과 입력 경로 확인, CSV와 WAV 검사 |
| `cache` | 발화별 캐시 생성과 재사용. `--limit`으로 앞부분만 처리하고 `--codec-from-bridge`로 이전 단독 학습 코드를 가져온다. |
| `verify` | 첫 발화의 기준 출력, LoRA 갱신 및 재로드 비교 |
| `benchmark` | `--batch`, `--rank`, `--steps`, `--longest`로 측정 조건 지정 |
| `train` · `resume` | `--epochs`, `--max-steps`, `--dry-run`, `--non-interactive` 지원. 재개 시 `--latest` 또는 `--checkpoint 경로` 지정 |
| `status` | 마지막 상태를 조회한다. 저장 중에 중단되어 `status.json`이 뒤처지면 최신 체크포인트에 포함된 상태를 읽는다. |
| `sample` | `--base`로 원본 합성. 어댑터는 최신 저장본 또는 `--step`, `--adapter`로 선택 |
| `export` | 기본은 합성용 가중치 생성. `--adapter-only`는 선택한 어댑터를 검사하고 경로 반환 |
| `replay` | 저장한 gradient의 연속 구간을 `--first`와 `--last`로 지정한다. `--lr-scale`은 Muon 학습률 배율이다. |

`benchmark` 혼합 배치와 구간별 측정 · `--mixed`로 실제 학습 배치를 고르고 `--profile`로 시간과 전문가 배정을 기록한다.

## 주요 TOML · 환경변수 옵션

| 키 / 환경변수 | 위치 | 기본값 · 용도 |
|---|---|---|
| `expert_mode` | `[training]` | `dense` / `compact` / `packed16` / `packed32` / `packed64` ([전문가 커널](expert_modes.md)) |
| `gradient_checkpointing` | `[training]` | `true` · `packed64`에서 `false`로 끄면 VRAM 여유 시 학습 가속 |
| `length_bucketing` | `[training]` | `false` · 비슷한 길이 발화끼리 묶어 패딩 절감 |
| `compile_model` | `[training]` | `false` · `torch.compile` 적용 (커스텀 CUDA/Triton 커널 제외) |
| `DRAMA_CODEC_DEVICE` | 환경변수 | `auto` / `cuda` / `cpu` · 24 GB GPU `sample`/`clone` 시 CPU 폴백 방지를 위해 `cuda` 권장 (Python API `sampling.sample_jsonl`의 `serve` 모드는 CUDA 고정) |

## 종료 코드 · 자동화

- **종료 코드**: `0` 성공 · `2` 명령/설정 · `3` 환경/메모리 · `4` 입력/파일 · `5` 모델/실행 실패 · `6` 수치 오차 초과
- **`--json` / `--dry-run`**: 모든 명령이 JSON 출력을 지원하며, 완료 여부는 `status --json`의 `report.complete`로 확인
- **재개 (`resume`)**: 같은 모델·설정·캐시 순서에서 체크포인트로 재개 (미구현: `model download`, `hf upload`)
