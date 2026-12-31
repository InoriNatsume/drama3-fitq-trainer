# 검증과 벤치마크 기준

학습·최적화·기법 실험에서 정확성, 속도·메모리, 옵티마이저 재생, 합성 품질을 일관되게 비교하기 위한 기준이다. 최신 L4 실측은 [L4 실측 03](reports/l4_03_native_pipeline.md)을 참고한다.

## 1. 구현 정확성 검증 (`verify` · `pytest`)

| 검사 | 비교 방법 | 합격 기준 |
|---|---|---|
| 입력 · 정렬 | 짧은 발화, 긴 발화, 잘린 입력, EOS 경계 검사 | 정수 코드와 위치 일치, 잘린 입력·누락 항목을 행 ID별로 보고 |
| 상태 · 출력 일치 | 동일 발화의 Backbone `q₀`·Audio Tower `q₁~q₉` 로짓을 기준 엔진과 비교 | `semantic` L2 ≤ 0.05 · KL ≤ 0.05, `codebook` L2 ≤ 0.025 · KL ≤ 0.02 |
| 인과성 | 미래 프레임과 같은 프레임의 미예측 코드를 변경 | 앞선 예측 출력 유지 |
| 어댑터 생명주기 | 비활성, 초기화, 1스텝 갱신, 저장 후 재로드, 병합 출력 비교 | 초기화 시 원본 일치, `reload_equal = True`, 유한한 gradient |
| 재개 (`resume`) | 체크포인트 복원 후 다음 업데이트 실행 | 다음 발화 ID, step, LR, RNG 상태 일치 |

## 2. 속도 · 자원 벤치마크 (`benchmark`)

- **3회 측정 규칙**: 조건당 3회 업데이트를 실행해 1회차(초기 할당)와 2·3회차(`repeat`, 정상 처리량)를 구분한다.
- **환경 기록**: GPU 모델, 드라이버, CUDA, Python, PyTorch, Triton, 모델 revision, 가용 RAM·VRAM·디스크를 함께 남긴다.
- **메모리 구분**: 장치 전체 VRAM(`device_used`)과 PyTorch `peak_allocated` / `peak_reserved`를 분리 기록한다. 조건 변경마다 peak 통계를 초기화한다.
- **구간 계측 (`--profile`)**: GPU 구간 경계에서 동기화해 Codec·Backbone 캐시 구간과 PyTorch `forward`·`backward`·`optimizer` 시간, MoE 전문가 배정(`padding_assignments`)을 분리한다.
- **회귀 판정**: L4 결과 JSON은 `python scripts/guards/check_l4_report.py <result.json>`으로 기준치(`scripts/guards/baseline_l4.json`)와 자동 비교한다.

## 3. Gradient 채취 및 옵티마이저 재생 (`replay`)

| 시점 | 기록 항목 | 활용 목적 |
|---|---|---|
| 본 학습 | 전체·코드별 loss, LR, clipping 전 gradient norm, clipping 배율, NaN/Inf 여부 | LR, warmup, clipping 조정 |
| 채취 구간 | 누적 후 clipping 전 FP32 gradient, 시작 어댑터·AdamW 상태 | 동일 gradient에서 AdamW vs Muon(또는 신규 옵티마이저) 1:1 재생 비교 |
| 재생 결과 | `adamw_ms` · `muon_ms`, 갱신 RMS, 방향 cosine similarity, 하강 방향 정렬도 | 본 학습 전 LR·momentum·weight decay 후보 선별 |

## 4. 학습 품질 평가

- 동일 대사, seed, temperature, top-p, 모델 revision에서 원본(`--base`)과 epoch별 어댑터 합성을 비교한다.
- 학습에 없는 문장의 음색·발음 일관성, 감정·연기 지시 반응, 보이스 클론 유지 여부를 구분해 기록한다.
- TensorBoard·`train.jsonl`에 전체 및 `semantic`/`codebook`/`q₁~q₉` 손실, LR, gradient norm, VRAM, 스텝 시간을 남긴다.
