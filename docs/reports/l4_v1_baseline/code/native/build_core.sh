#!/usr/bin/env bash
# Colab only. Extract committed files into a fresh tree, leaving the checkout alone.
set -euo pipefail

upstream=${1:?Usage: bash native/build_core.sh PATH_TO_SAY_A}
revision=4fe7f082d9929517850f0dc3c2096dbebb90ee26
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -f "$upstream" ]]; then
    archived=$(gzip -dc "$upstream" | { git get-tar-commit-id; cat >/dev/null; })
    [[ "$archived" == "$revision" ]] || { echo "Unexpected Say-A revision" >&2; exit 1; }
else
    git -C "$upstream" cat-file -e "$revision^{commit}"
fi
mkdir -p "$here/../build"
work=$(mktemp -d "$here/../build/fitq2.XXXXXXXX")
printf 'Build directory: %s\n' "$work"
if [[ -f "$upstream" ]]; then
    tar -xzf "$upstream" -C "$work" LICENSE NOTICE native/fitq2
else
    git -C "$upstream" archive "$revision" LICENSE NOTICE native/fitq2 |
        tar -x -C "$work"
fi
patch --batch --fuzz=0 --directory="$work" -p1 < "$here/say-a-core.patch"
patch --batch --fuzz=0 --directory="$work" -p1 < "$here/training.patch"
patch --batch --fuzz=0 --directory="$work" -p1 < "$here/prefix.patch"
patch --batch --fuzz=0 --directory="$work" -p1 < "$here/backbone-overlay.patch"
cp "$here/trainer_bridge.cpp" "$work/native/fitq2/"

generator=()
if command -v ninja >/dev/null; then
    generator=(-G Ninja)
fi
cmake -S "$work/native/fitq2" -B "$work/out" "${generator[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DSAY_A_BACKEND=CUDA \
    -DCMAKE_CUDA_ARCHITECTURES=native -DSAY_A_BUILD_APP=OFF -DBUILD_TESTING=ON
cmake --build "$work/out" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" \
    --target drama_bridge say_a_engine say_a_codec fitq2_m2_engine_tests fitq2_m3_codec_tests
ln -sfnT "$work/out/drama_bridge" "$here/../build/drama_bridge"
printf 'Core targets: %s/out\n' "$work"
