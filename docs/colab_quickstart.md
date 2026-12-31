# Colab L4에서 첫 실행

- Python 3.11 이상과 CUDA 지원 PyTorch
- Say-A [고정 커밋](../CREDITS.md) `4fe7f08`을 포함한 저장소 경로 `reference_repo/say-a`
- [예제 설정](../train.example.toml)의 모델 경로 `models/`와 데이터 경로 `data/wav/`, `data/captions.csv`

프로젝트 루트에서 실행한다. 중단된 학습은 `train` 대신 `resume`을 사용한다.

```bash
set -e
cfg=train.example.toml
bash scripts/run_colab.sh setup reference_repo/say-a   # 패키지 설치 · Say-A 브리지 빌드 · pytest
bash scripts/run_colab.sh prepare "$cfg"               # doctor · 데이터 검사 · 캐시 생성 · verify · dry-run
bash scripts/run_colab.sh benchmark "$cfg"             # 속도·VRAM 3스텝 측정 (--longest, --mixed, --profile 추가 가능)
bash scripts/run_colab.sh train "$cfg"                 # 본 학습 실행 (비대화형)
# bash scripts/run_colab.sh resume "$cfg"              # 중단된 학습을 최신 체크포인트에서 재개
bash scripts/run_colab.sh sample "$cfg"                # 최신 어댑터 비교 합성 (DRAMA_CODEC_DEVICE=cuda 기본, --base로 원본)
bash scripts/run_colab.sh export "$cfg"                # 추론용 병합 가중치·오버레이 내보내기 (--adapter-only 가능)
```

[CLI와 설정](cli_and_config.md) · [전문가 커널](expert_modes.md)
