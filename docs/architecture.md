# 아키텍처 개요

Drama 3의 앞부분(Codec + Backbone 0~31층)은 사전 캐시로 고정하고, 뒷부분(Backbone 32~39층 + Audio Tower 13층)만 PyTorch에서 LoRA로 공동 학습한다.

```mermaid
flowchart LR
  subgraph Native["Say-A 브리지 (build/drama_bridge)"]
    ENC["Codec 인코딩"] --> PRE["Backbone 0~31층"]
  end
  subgraph PyTorch["PyTorch 학습 (src/drama_trainer)"]
    CACHE[("codec-v2 · prefix32")] --> TRAIN["32~39층 + Audio Tower LoRA"]
  end
  subgraph Infer["추론 (Say-A + Overlay)"]
    ADP["adapter.safetensors"] --> OV["병합 · 오버레이"] --> GEN["sample / clone / serve"]
  end
  PRE --> CACHE
  TRAIN --> ADP
```

## 어디를 보면 되나

| 구역 | 위치 | 역할 |
|---|---|---|
| CLI · 설정 · 입력 검사 | `src/drama_trainer/` (`cli`, `config`, `doctor`, `dataset`) | 명령 진입점, TOML 검증, 환경·WAV/CSV 검사 |
| 캐시 · 런타임 | `src/drama_trainer/` (`runtime`, `cache`) | 모델 식별, 2단계 캐시 생성·복원 |
| 모델 · 커널 | `src/drama_trainer/` (`backbone`, `tower`, `joint`, `fitq_weights`, `packed_cuda`, `fitq_matmul.cu`, `triton_delta`) | 32~39층 백본, 13층 오디오 타워, FITQ2/MoE/DeltaNet 커널 |
| 학습 · 검증 · 실험 | `src/drama_trainer/` (`training`, `joint_verify`, `parity`, `experiments`, `expert_compare`, `profiling`) | 학습 루프, 원본 대비 수치 검증, 벤치마크·프로파일·`replay` |
| 추론 연동 | `src/drama_trainer/` (`sampling`) | 어댑터 오버레이 생성 및 브리지 호출 |
| 네이티브 패치 | `native/` (`build_core.sh`, `trainer_bridge.cpp`, 4개 `.patch`) | Say-A 고정 커밋에서 코어·캐시·오버레이용 브리지 빌드 |

## 핵심 설계 경계 (코드만 봐서는 놓치기 쉬운 점)

- **왜 32층에서 자르나**: 0~31층 출력을 캐시해 두면 학습 시 24 GB GPU에서 뒷 8층과 Audio Tower만 올려 공동 학습할 수 있다.
- **무엇이 학습되고 동결되나**: 32~39층 Attention·Shared MLP와 Audio Tower에만 LoRA를 학습한다. Codec, 0~31층, MoE 라우터 및 256개 개별 전문가는 동결한다([전문가 커널](expert_modes.md)).
- **캐시와 뒷단 분리**: 32층 캐시 키에는 브리지 바이너리 해시가 들어가지 않아, 뒷단 커널·학습 코드를 바꿔도 기존 캐시를 그대로 재사용한다.
- **추론 시 LoRA 적용 방식**: 원본 가중치 파일은 건드리지 않는다. Audio Tower 변화량은 임시 오버레이에 병합하고, 32~39층 Backbone은 저랭크 항을 추론 중 출력에 덧씌운다.
- **프로세스 분리**: 캐시 생성 시 Codec 인코딩과 0~31층 추출은 VRAM 충돌을 피하기 위해 별도 브리지 프로세스로 나뉜다.
