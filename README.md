# Drama 3 FITQ Trainer

[Colab 실행 절차](docs/colab_quickstart.md) · WAV와 대본으로 Drama 3의 Backbone 마지막 8층과 Audio Tower에 LoRA를 학습하고, Say-A에서 참조 음성 없이 비교 합성을 실행한다.

```mermaid
flowchart LR
  A[WAV + 대본] --> B[Codec과 Backbone 앞 32층]
  B --> C[발화별 캐시]
  C --> D[마지막 8층과 Audio Tower 공동 학습]
  D --> E[어댑터]
  E --> F[Say-A 비교 합성]
```

| 시작점 | 확인할 내용 |
|---|---|
| [개발 방향](docs/v1_scope.md) · [v2 로드맵](docs/v2_roadmap.md) | v1 범위와 독립형 모듈 플랫폼(v2) 전환 계획 |
| [기술 설계](docs/architecture.md) · [전문가 커널](docs/expert_modes.md) | 모듈 구조, 캐시·학습·추론 흐름, MoE CUDA·FWHT 커널 |
| [CLI와 설정](docs/cli_and_config.md) · [샘플 TOML](train.example.toml) | 지원 명령과 공동 학습 설정 예시 |
| [실험 설계](docs/verification_and_benchmark.md) · [L4 리포트 (v1](docs/reports/l4_v1_baseline.md) · [v2)](docs/reports/l4_v2_optimized.md) | 검증 설계와 L4 초기(v1)·최적화(v2) 실측 보고서 |
| [출처 및 라이선스](CREDITS.md) | 기반 모델·패치·참고 프로젝트 라이선스 |

## 추후 과제

- **데이터셋 숨소리 포착 및 전처리**: 학습 음성에서 숨소리를 탐지·분리하는 방법 조사 및 전처리 파이프라인 검토.
- **보이스 클론 능력 보존 및 회로 분석(XAI/MI)**: LoRA 학습 후에도 보이스 클론 능력을 유지하는 방법 검토와 모델 내부 보이스 클론 회로 분석(XAI/MI).
- **설계·기술 선택 및 학습 설정 근거 확보**: 현재 LoRA 하이퍼파라미터(`rank`·`alpha`·`dropout`·`learning_rate`·`epochs` 등)가 외부 저장소 예시 설정에 의존하고, 주요 기술·설계 선택 이유도 체계적 비교 근거가 부족하므로 데이터 규모와 조건에 맞는 자체 실험·의사결정 근거 정립 필요.
- **Muon 본 학습 테스트**: 구현된 `torch.optim.Muon` 경로로 본 학습을 실행해 AdamW 대비 수렴과 음질 비교.
- **모듈형 학습·추론 플랫폼(v2) 확장**: 새로운 TTS 모델, 양자화 포맷, 커스텀 커널·최적화 기법, 학습·옵티마이저 기법이 나와도 코어를 고치지 않고 해당 모듈만 교체·조합할 수 있는 플러그인 구조로 전환([v2 로드맵](docs/v2_roadmap.md)).

Built with Fish Audio

이 프로젝트의 자체 저작물에는 [CC BY-NC-SA 4.0](LICENSE)을 적용한다. 모델과 외부 구성 요소의 조건은 각각의 원본 라이선스를 따른다.
