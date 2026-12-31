# 기술 이슈 기록

| ID | 담당 (모델 · 추론 강도) | 분류 | 발생한 문제 | 원인 |
|---|---|---|---|---|
| **ISS-01** | Codex (`gpt-6.3-astra` · high) | 검증 | 기준(`dense`) 자체 반복 노이즈가 588곳인데 `packed16`과의 52곳 차이를 회차별 재추적하며 GPU 시간을 소모하고 속도·VRAM 실측을 누락 | 기준 반복 노이즈 대비 과도한 1-ULP·라우팅 일치 추적 |
| **ISS-02** | Codex (`gpt-6.3-astra` · high) | 검증 | `compact` 패딩 제거 시 반올림 1스텝(최대 0.03125) 차이로 라우팅 51곳이 바뀌자 결함 취급해 패딩 1,256행을 유지하고 후속 최적화를 차단 | 행 수 변화에 따른 cuBLAS split-K 전환 반올림 차이를 bit-exact 결함으로 오판 |
| **ISS-03** | Codex (`gpt-6.3-astra` · high) | 측정 | 1,746개 텐서 전수 ULP 덤프(414 KB)·다중 해시·프로비넌스 로깅에 과투자하면서 정작 `packed` 계열 속도·VRAM 기준선은 미측정 | 방어적 무결성 로깅이 성능 실측보다 우선됨 |
| **ISS-04** | Antigravity (`Gemini Neon` · high) | 측정 | 벤치마크 스크립트가 9개 조합 루프 안에서 `Run.open()`을 매번 재호출해 20 GB 모델 전체 SHA-256을 9회 반복 계산(~30초×9) | 루프 외부 1회 호출 후 `replace()` 재사용 대신 매 반복 `Run.open()` 호출 |
| **ISS-05** | Antigravity (`Gemini Neon` · high) | 측정 | `length_bucketing=True`를 길이 편차가 큰 8행 부분집합(`[44..315]`)으로 측정해 `mb=[1]*8`(2,296 ms)로 왜곡(전체 데이터셋 실측 658.9 ms, `mb=[8]` 88.2%) | 분포 의존 최적화를 8행 표본으로 벤치마크 |
| **ISS-06** | Codex (`gpt-6.3-astra` · high) | MoE | 256개 전문가를 최다 배정 1개 기준으로 직사각형 0-padding `bmm` 실행(최대 42.6배 낭비) + 매 층 `int(counts.max())` 동기화 + 12 GiB BF16 전면 전개로 checkpointing 강제 | 가변 길이 MoE를 직사각형 `bmm`으로 구현하고 동결 가중치를 로딩 시 전면 전개 |
| **ISS-07** | Codex (`gpt-6.3-astra` · high) | CUDA 커널 | 초기 `fitq_matmul.cu`가 `dense` 대비 4%대 개선에 그치고 `packed64`가 `packed16`보다 오히려 느림 | 초소형 타일(`16×16`) HBM 중복 로드, `rows=64` 스레드 87.5% 유휴, 직렬 `__syncthreads()`, 2바이트 스칼라 로드, 빈 전문가 포함 32,768 CTA 발사, 매 프로세스 `nvcc` 재컴파일 |
| **ISS-08** | Codex (`gpt-6.3-astra` · high) | 커널 | 참조 엔진에 1-warp FWHT 융합 커널이 있는데 밀집 FP32 `SGEMM` + 층당 90개 비융합 커널로 구현해 `ckpt=False` 시 activation 13.2 GB 팽창 | 구조화 변환과 STE/SwiGLU를 PyTorch eager 비융합 연산으로 구현 |
| **ISS-09** | Codex (`gpt-6.3-astra` · high) | 학습 루프 | 융합 `wqkv`/`w13` 재분할, GQA `repeat_interleave(8)` 복제, Python 청크 DeltaNet, 256 전체 `argsort`, 핫 루프 매 스텝 동기 I/O·프레임 재검증·`isfinite` 루프·비융합 AdamW | 비동기 파이프라인·기존 융합 구조를 고려하지 않은 직렬 구현 |
| **ISS-10** | Codex (`gpt-6.3-astra` · high) | 추론 패치 | `backbone-overlay.patch` 초판이 Say-A 핵심 융합 4종(`fused_qkvz` 등)을 전부 끄고 SM 점유 1.7% 소형 커널을 토큰당 ~185회 추가 발사 | 융합 출력 슬라이스 누적 대신 비융합 개별 선형층 경로로 우회 |
| **ISS-11** | Codex (`gpt-6.3-astra` · high, 초판·W5) | 추론 설정 | 초판 `CodecDevice::Cpu` 하드코딩·`struct.pack` 파이프, W5 `DRAMA_CODEC_DEVICE=auto` 기본값에서 24 GB GPU CPU 폴백(~7,600 ms/s, 14배 저하) | 모델 로드 후 실제 여유 VRAM(~2.5~3.5 GB)과 Say-A `>= 5200 MiB` 임계치 미대조 |
| **ISS-12** | Codex (`gpt-6.3-astra` · high, 초판·W1/W4/W5) | 호환·테스트 | ① W1 `struct Tile` 익명 `namespace`로 C++20 `build_tiles` 심볼 숨김 ② W1 테스트 `expert` `int64` vs CUDA `int32` 불일치 ③ W4 `replay()` fused AdamW 복원 누락 ④ 초판 미존재 심볼 import 방치 ⑤ W5 Windows mmap 덮어쓰기 실패 | CPU 전용 테스트 한계 + 호출처 전수 확인 누락 + OS 파일 잠금 미고려 |
| **ISS-13** | Antigravity (`Gemini Neon` · high) · 실험 | 학습·데이터 | ~4시간(3,790건) 데이터 4 epoch에서 E2~E4 숨소리 과적합, 3-ref `base` 클론 대비 열세, 공동 학습 어댑터에서 Audio Tower 단독 해제 시 품질 악화 | 다중 epoch에서 원 녹음 들숨·호흡 암기 + 공동 학습 Backbone과 순정 Audio Tower 간 분포 불일치 |
