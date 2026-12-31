#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: bash scripts/run_colab.sh <command> <path> [extra args...]

  setup     <SAY_A_PATH>              Install, build the bridge, and run tests
  run       <CONFIG> [extra args...]  Run enabled pipeline stages
  prepare   <CONFIG>                  Check inputs, verify, cache, and dry-run
  benchmark <CONFIG> [extra args...]  Measure 3 steps with batch 8 and rank 16
  train     <CONFIG> [extra args...]  Start non-interactive training
  resume    <CONFIG> [extra args...]  Resume from the latest checkpoint
  sample    <CONFIG> [extra args...]  Generate audio (CUDA codec by default)
  export    <CONFIG> [extra args...]  Export weights
EOF
    exit 2
}

[[ -n ${2:-} ]] || usage
command=$1
if [[ $command == setup ]]; then
    [[ $# -eq 2 ]] || usage
    SAY_A_PATH=$2
    python -m pip install -e '.[train]'
    bash native/build_core.sh "$SAY_A_PATH"
    pytest -q
    exit 0
fi

CFG=$2
shift 2
case "$command" in
    run)
        DRAMA_CODEC_DEVICE="${DRAMA_CODEC_DEVICE:-cuda}" drama-trainer run --config "$CFG" --non-interactive "$@"
        ;;
    prepare)
        [[ $# -eq 0 ]] || usage
        drama-trainer doctor --config "$CFG"
        drama-trainer dataset validate --config "$CFG"
        drama-trainer cache --config "$CFG" --limit 1
        drama-trainer verify --config "$CFG"
        drama-trainer cache --config "$CFG"
        drama-trainer train --config "$CFG" --dry-run
        ;;
    benchmark)
        drama-trainer benchmark --config "$CFG" --batch 8 --rank 16 --steps 3 "$@"
        ;;
    train)
        drama-trainer train --config "$CFG" --non-interactive "$@"
        ;;
    resume)
        drama-trainer resume --config "$CFG" --latest "$@"
        ;;
    sample)
        DRAMA_CODEC_DEVICE="${DRAMA_CODEC_DEVICE:-cuda}" drama-trainer sample --config "$CFG" "$@"
        ;;
    export)
        drama-trainer export --config "$CFG" "$@"
        ;;
    *)
        usage
        ;;
esac
