# Colab L4 실행 절차

- Python 3.11 이상과 CUDA 지원 PyTorch
- [예제 설정](../train.example.toml) 또는 [L4 프리셋](../presets/l4-joint-packed64.toml)의 모델 경로 `models/`와 데이터 경로 `data/wav/`, `data/captions.csv`
- `sample`/`verify` 실행 시에는 `native/` C++ 추론 브리지([CREDITS.md](../CREDITS.md) 참조)를 빌드한다.

프로젝트 루트에서 실행한다.

```bash
set -e
python -m pip install -e '.[train]'
cfg=train.example.toml

# 1. TOML에서 켠 단계 일괄 실행 (완료 단계는 재실행 시 자동 건너뜀)
drama-trainer run --config "$cfg" --non-interactive

# 2. 개별 단계 실행 · 벤치마크 · 재개
drama-trainer benchmark --config "$cfg" --batch 8 --rank 16 --steps 3 --longest
drama-trainer resume --config "$cfg" --latest

# 3. 비교 합성(sample) 또는 로짓 대조(verify) 실행 시 추론 브리지 빌드
# bash scripts/run_colab.sh setup reference_repo/say-a
# DRAMA_CODEC_DEVICE=cuda drama-trainer sample --config "$cfg"
```

[CLI와 설정](cli_and_config.md) · [아키텍처 개요](architecture.md) · [전문가 커널](expert_modes.md)
