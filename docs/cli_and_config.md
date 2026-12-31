# CLI와 설정 규약

단일 진입점 `drama-trainer run --config`로 TOML에 켠 단계를 한 번에 실행하고, 개별 하위 명령으로도 각 단계를 독립 실행할 수 있다.

```mermaid
flowchart LR
  RUN["run --config"] --> D[doctor] --> V[validate] --> C[cache] --> Q[verify] --> T[train] --> S[sample] --> E[export]
  T --> R[resume]
  T --> U[status]
  T --> B[benchmark]
  T -->|gradient 저장 시| P[replay]
```

모든 명령에 `--config`가 필요하다. 상대 경로는 실행 디렉터리를 기준으로 해석하며, `--audio-dir`와 `--metadata`는 TOML의 입력 경로보다 우선한다.

## 1. CLI 명령

| 명령 | 용도와 주요 옵션 |
|---|---|
| `run` | TOML의 `[pipeline]`에서 `true`로 켠 단계를 순서대로 실행. 완료 단계는 `stage-report.json` 기준으로 건너뛰고 재개 가능 (`--dry-run` 지원) |
| `doctor` · `dataset validate` | 실행 환경과 입력 경로 확인, CSV와 WAV 검사 |
| `cache` | 발화별 캐시 생성·재사용 (`--limit`, `--codec-from-bridge`) |
| `verify` | 첫 발화의 원본 기준 로짓 대조, LoRA 1스텝 갱신·저장·재로드 일치 확인 |
| `benchmark` | `--batch`, `--rank`, `--steps`, `--longest`, `--mixed`, `--profile` 지원 |
| `train` · `resume` | `--epochs`, `--max-steps`, `--dry-run`, `--non-interactive`, 재개 시 `--latest` 또는 `--checkpoint` |
| `status` | 마지막 실행 상태 및 체크포인트 기준 진행률 조회 |
| `sample` · `export` | `--base` / `--step` / `--adapter`, `export`는 `--adapter-only` 지원 |
| `replay` | 저장된 gradient 연속 구간 재생 (`--first`, `--last`, `--lr-scale`) |

## 2. TOML 설정 규약 (`pydantic` v2)

- **숨은 GPU 기본값 없음**: 모든 단계와 세부 옵션은 TOML에 명시한다.
- **선택적 프리셋 상속 (`extends`)**: 자주 쓰는 조합은 `presets/*.toml` 일반 TOML 파일로 두고, `extends = "presets/..."`(또는 리스트)로 불러와 필요한 키만 덮어쓴다.
- **엄격 검증 · 100% 재현**: 정의되지 않은 오타 키는 `extra="forbid"`로 즉시 차단한다. 실행 시 최종 병합 설정을 출력 폴더의 `resolved-config.toml`에 저장한다.
- **버전 호환**: 기본은 `schema_version = 2`이며, 기존 `schema_version = 1` 설정도 자동 변환해 호환 유지한다.

```toml
schema_version = 2
extends = "presets/l4-joint-packed64.toml"  # 선택 사항 (문자열 또는 리스트)

[pipeline]
doctor = true
validate = true
cache = true
verify = false
train = true
sample = false
export = true

[dataset]
audio_dir = "./data/wav"
metadata = "./data/captions.csv"

[cache]
backend = "native"

[training]
epochs = 2
micro_batch_size = 8
learning_rate = 4e-5
gradient_checkpointing = false
length_bucketing = true

[kernel]
expert_mode = "packed64"
compile_model = false

[adapter]
type = "lora"
rank = 16
alpha = 32

[optimizer]
type = "adamw"
fused = true
```

## 3. 주요 옵션 · 환경변수

| 키 / 환경변수 | 위치 | 기본값 · 용도 |
|---|---|---|
| `backend` | `[cache]` | `"native"` (v2 기본, 32층 분할 전용) / `"say_a"` (v1 변환 기본, 32·40층 분할) |
| `expert_mode` | `[kernel]` (v1: `[training]`) | `dense` / `compact` / `packed16` / `packed32` / `packed64` ([전문가 커널](expert_modes.md)) |
| `gradient_checkpointing` | `[training]` | `true` · `packed64`에서 `false`로 끄면 VRAM 여유 시 학습 가속 |
| `length_bucketing` | `[training]` | `false` · 비슷한 길이 발화끼리 묶어 패딩 절감 |
| `compile_model` | `[kernel]` (v1: `[training]`) | `false` · `torch.compile` 적용 (커스텀 CUDA/Triton 커널 제외) |
| `DRAMA_CODEC_DEVICE` | 환경변수 | `auto` / `cuda` / `cpu` · 24 GB GPU `sample`/`clone` 시 CPU 폴백 방지를 위해 `cuda` 권장 (`serve` 모드는 CUDA 고정) |

### 캐시 재사용

- `reuse = true`이면 두 경로가 같은 `codec-v2`·`prefix32` 파일을 재사용한다. 경로별로 새로 생성하려면 `cache.dir`을 분리한다.
- Say-A 브리지는 `backend = "say_a"`, `verify`, `sample`, `clone`, `serve`에 필요하다. `native` 캐시에 첫 행의 비교 파일이 없으면 `verify`가 해당 프레임으로 Say-A 기준값을 메모리에 생성한다.

### 캐시 수치 대조

```bash
python scripts/guards/check_b_parity.py --config train.example.toml --bridge build/drama_bridge --limit 3 --json parity.json
```

Colab L4에서 CSV 첫 3행을 두 경로로 새로 계산한다. `--json`만 지정하면 JSON은 표준 출력, 표는 표준 오류로 보낸다.

| 항목 | 비교 기준 | 행별 합격 조건 |
|---|---|---|
| Prompt | 토큰 ID 일치율 | 100% |
| 코덱 | q0·q1~q9 일치율, 복원 파형의 길이·유한성·진폭 | 참고용 |
| `isolated` | 같은 Say-A 프레임의 0~31층 출력 | 상대 L2 ≤ 0.05, cosine ≥ 0.995 |
| `end-to-end` | 각 경로의 프레임으로 계산한 출력. 길이가 다르면 짧은 쪽 끝을 0으로 채움 | 참고용 |

모든 행이 통과하면 스크립트 종료 코드는 `0`, 기준을 벗어나면 `1`이다.

## 4. 종료 코드 · 리포트

- **종료 코드**: `0` 성공 · `2` 명령/설정 오류 · `3` 환경/메모리 오류 · `4` 입력/파일 오류 · `5` 모델/실행 실패 · `6` 수치 오차·NaN 초과
- **에러 표기**: `[단계/부품]` 형식으로 원인을 표시하며, Say-A 브리지 실패 시 `stderr` 끝부분을 함께 출력한다.
- **리포트**: 모든 명령이 `--json`을 지원하며, `run` 실행 시 단계별 입출력·장치·커널·소요 시간을 `stage-report.json`에 기록한다.
