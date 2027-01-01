#!/bin/bash
# build.sh [out-dir]
#
# The whole build, the same here and in .github/workflows/release.yml:
#   1. fetch COCO val2017 and its annotations, hash-checked (coco.txt)
#   2. export the int8 model to the blob majestic's engine loads (person.qnet)
#   3. build the engine's tools for this host, and for ARMv7 with NEON (the
#      camera's path), run the ARM ones under qemu-arm
#   4. check both against the reference arithmetic on 40 crops, bit for bit:
#      nothing below is measured on an engine that does not compute the model
#   5. measure the presets on the labelled crops (points.py) and write
#      person.json and points.md
#   6. the drum model the same way: export drum.qnet, run it on the host and
#      on ARMv7 NEON under qemu over crops cut from the same COCO images
#      (drum_crops.py), check both against the reference bit for bit, input
#      and logits, and require the two to agree byte for byte
#   7. person-try (tools/try/) for the host and ARMv7, checked to agree on
#      the same pictures, and its model input against tools/crops.py's
#   8. person-bench (tools/bench/): the detector's speed on a camera, with the
#      model inside; both builds must compute the results it checks itself by
#   9. SHA256SUMS of everything published
#
# Needs Python 3.11 with requirements.txt, gcc, gcc-arm-linux-gnueabihf and
# qemu-user-static.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -m "${1:-$src/out}")
cache=$src/.cache
mkdir -p "$out" "$cache"

bash "$src/scripts/fetch.sh" "$src/coco.txt" "$cache"
# Extracted fresh every build, from the archives just hash-checked: files left
# in a reused output directory are not what was pinned.
coco=$out/coco
rm -rf "$coco" "$out/eval"
mkdir -p "$coco"
unzip -qo -d "$coco" "$cache/val2017.zip"
unzip -qo -d "$coco" "$cache/annotations_trainval2017.zip" annotations/instances_val2017.json

python3 "$src/tools/export_qnet.py" "$src/models/person/model.onnx" "$out/person.qnet"

cflags=(-O2 -std=c11 -Wall -Wextra -I"$src/engine")
gcc "${cflags[@]}" -o "$out/dets" "$src/tools/dets.c" "$src/engine/qnet.c" -lm
gcc "${cflags[@]}" -o "$out/dump_heads" "$src/tools/dump_heads.c" "$src/engine/qnet.c" -lm
# _FILE_OFFSET_BITS: a 32-bit readdir cannot return the 64-bit directory
# offsets some host filesystems hand out, and finds nothing.
arm=(arm-linux-gnueabihf-gcc "${cflags[@]}" -D_FILE_OFFSET_BITS=64 -static -march=armv7-a -mfpu=neon -mfloat-abi=hard)
"${arm[@]}" -o "$out/dump_heads.arm" "$src/tools/dump_heads.c" "$src/engine/qnet.c" -lm
"${arm[@]}" -o "$out/dets.arm" "$src/tools/dets.c" "$src/engine/qnet.c" -lm

python3 "$src/tools/crops.py" "$coco" "$out/eval"
mapfile -t sample < <(ls "$out"/eval/crops/*.nv21 | sort | awk 'NR % 75 == 1' | head -40)
for run in "$out/dump_heads" "qemu-arm-static $out/dump_heads.arm"; do
	rm -f "$out"/eval/crops/*.heads
	$run "$out/person.qnet" "${sample[@]}"
	echo "== exactness: ${run%% *}"
	python3 "$src/tools/check_exact.py" "$src/models/person/model.onnx" "${sample[@]}"
done
rm -f "$out"/eval/crops/*.heads

"$out/dets" "$out/person.qnet" "$out/eval/crops" > "$out/dets.txt"
# The camera's path must find the same boxes, not just the same heads.
qemu-arm-static "$out/dets.arm" "$out/person.qnet" "$out/eval/crops" > "$out/dets.arm.txt"
cmp "$out/dets.txt" "$out/dets.arm.txt" || { echo "ARM and host detections differ"; exit 1; }

python3 "$src/tools/points.py" "$out/eval/labels.json" "$out/dets.txt" \
	"$out/person.json" "$out/points.md"

# person-try (tools/try/): the detector on anyone's pictures, static for the
# host and for ARMv7 so it runs on a camera. The two must say the same thing
# about the same pictures, box for box and score for score.
tryflags=("${cflags[@]}" -Wno-unused-function -I"$src/tools/try")
gcc "${tryflags[@]}" -static -o "$out/person-try-x86_64" "$src/tools/try/person_try.c" "$src/engine/qnet.c" -lm
"${arm[@]}" -Wno-unused-function -I"$src/tools/try" -o "$out/person-try-armv7" \
	"$src/tools/try/person_try.c" "$src/engine/qnet.c" -lm
mapfile -t pics < <(ls "$coco"/val2017/*.jpg | sort | head -20)
"$out/person-try-x86_64" -m "$out/person.qnet" -p 200 "${pics[@]}" > "$out/try.host.txt"
qemu-arm-static "$out/person-try-armv7" -m "$out/person.qnet" -p 200 "${pics[@]}" > "$out/try.arm.txt"
cmp "$out/try.host.txt" "$out/try.arm.txt" || { echo "person-try: ARM and host differ"; exit 1; }
# And what it hands the model is what tools/crops.py would cut: the same crops
# from lossless copies of six pictures, shrunk (-p 200), enlarged (-p 60) and
# whole (-p 0), within one code value of OpenCV's INTER_AREA and crops.py's
# NV21 on every sample (float rounding order).
rm -rf "$out/try_png" && mkdir -p "$out/try_png"
for f in "${pics[@]:0:6}"; do
	python3 -c "import cv2,sys; cv2.imwrite(sys.argv[2], cv2.imread(sys.argv[1]))" \
		"$f" "$out/try_png/$(basename "$f" .jpg).png"
done
for p in 200 60 0; do
	rm -rf "$out/try_dump"
	"$out/person-try-x86_64" -m "$out/person.qnet" -p "$p" -d "$out/try_dump" "$out"/try_png/*.png > /dev/null
	python3 "$src/tools/try/check_input.py" "$out/try_dump" 1
done

# person-bench: one file to run on a camera. It fails by itself when its
# results are not the reference ones, which change with the model.
bench=(-D_FILE_OFFSET_BITS=64 -DMODEL="\"$out/person.qnet\"" "$src/tools/bench/person_bench.c" "$src/engine/qnet.c" -lm)
gcc "${cflags[@]}" -o "$out/person-bench" "${bench[@]}"
"${arm[@]}" -s -o "$out/person-bench-armv7" "${bench[@]}"
"$out/person-bench" 1
qemu-arm-static "$out/person-bench-armv7" 1

# The drum model: a classifier, so its whole output is checked, every crop.
python3 "$src/tools/export_qnet.py" "$src/models/drum/model.onnx" "$out/drum.qnet"
gcc "${cflags[@]}" -o "$out/classify" "$src/tools/meters/classify.c" "$src/engine/qnet.c" -lm
"${arm[@]}" -o "$out/classify.arm" "$src/tools/meters/classify.c" "$src/engine/qnet.c" -lm
python3 "$src/tools/meters/drum_crops.py" "$coco" "$out/drum_crops.raw" 400
for target in host arm; do
	run=("$out/classify")
	[ "$target" = arm ] && run=(qemu-arm-static "$out/classify.arm")
	rm -f "$out/drum_crops.raw.out"
	"${run[@]}" "$out/drum.qnet" "$out/drum_crops.raw"
	echo "== drum exactness: $target"
	python3 "$src/tools/meters/check_drum.py" "$src/models/drum/model.onnx" "$out/drum_crops.raw" 0
	mv "$out/drum_crops.raw.out" "$out/drum_crops.$target.out"
done
cmp "$out/drum_crops.host.out" "$out/drum_crops.arm.out" ||
	{ echo "ARM and host drum outputs differ"; exit 1; }

cd "$out" && sha256sum person.qnet person.json drum.qnet person-try-x86_64 person-try-armv7 person-bench-armv7 > SHA256SUMS && cat SHA256SUMS
