# Training the person detector

The code that made `models/person/model.onnx`, so anyone can retrain it,
fine-tune it on their own camera, or try a different recipe. MIT, as is the
rest of this repository.

| file | what it does |
|---|---|
| `train.py` | the model (MobileNetV1-0.25, FPN-lite, an anchor-free head at strides 8/16/32, YUV in) and its training on COCO 2017 person boxes |
| `finetune.py` | fine-tunes a checkpoint on one camera's own crops, with COCO mixed back in |
| `export_onnx.py` | a checkpoint as the float ONNX the next step takes |
| `quantize.py` | static int8 (QDQ, per-channel weights, entropy calibration) on NV21 crops |

After `quantize.py`, `tools/export_qnet.py` makes the blob majestic loads, and
`scripts/build.sh` checks it and measures its presets as it does for the
release.

```sh
pip install -r models/person/train/requirements.txt   # torch, onnx, onnxruntime, pillow
python3 models/person/train/train.py --coco train2017 --ann annotations/instances_train2017.json --out ckpt
python3 models/person/train/finetune.py --cam mycam --ckpt ckpt/final.pt \
    --coco train2017 --ann annotations/instances_train2017.json --out ft
python3 models/person/train/export_onnx.py ft/final.pt ft.onnx
python3 tools/crops.py val2017_dir eval            # NV21 crops to calibrate on
python3 models/person/train/quantize.py ft.onnx ft_int8.onnx eval/crops 500
python3 tools/export_qnet.py ft_int8.onnx person.qnet
```

`train.py` runs 40 epochs, batch 64, AdamW at 2e-3 with three warm-up epochs
and a cosine decay, horizontal flips only. A GPU is assumed; on CPU it runs,
slowly.

## Fine-tuning on your own camera

`finetune.py --cam DIR` reads `DIR/index.json`:

```json
[{"file": "000001.nv21", "boxes": [[163, 90, 211, 140]]},
 {"file": "000002.nv21", "boxes": []}]
```

Each box is `x0, y0, x1, y1` in the crop's own 320x192 pixels; an empty list
is a crop with nobody in it, and those matter as much as the people (they are
what keeps it from firing on your scene). A crop is either the raw 320x192
NV21 a camera dumps, or a JPEG/PNG resized to 320x192.

`person-try -p <height> -d DIR pictures/` writes exactly this from ordinary
pictures, with the model's own boxes as the first draft: fix the boxes it got
wrong, add the people it missed, delete the ones that are not people.

Majestic writes the crops it scans with `objectDetect.dump: /tmp/crops`
(`dumpMinScore` keeps those the model scored at least that much, and a
thin sample of the rest). Use 0 to collect what the model currently misses.
They go to RAM, so collect a few hundred at a time. Each file is named
`<n>_s<score>_320x192_<x>_<y>_<w>_<h>.nv21`. Box the people in them, write
the index, and fine-tune. `tools/try/person-try` (top-level README) then shows
whether the new model does better on your pictures, before a camera ever loads
it.

## How the shipped model was made

1. `train.py` with the defaults above on COCO 2017 train, person boxes: the
   base checkpoint.
2. `finetune.py` from that checkpoint on 2554 crops from a lab camera's street
   view, day and night (ninth round, "ft9"). The people in them were boxed by
   a much larger detector (YOLO11x, with CLAHE on what it saw at night, but
   never on the crop written for training) and checked by hand. Those crops
   show real people in a public place, so they are **not published**, and the
   exact command of that round was not recorded. This `finetune.py` reads the
   camera's NV21 directly, with the same conversion `quantize.py` calibrates
   with.
3. `export_onnx.py`, then `quantize.py` on 500 crops from the same camera.

So the shipped model cannot be rebuilt byte for byte from what is here. What
can be shown is that the recipe is the one that made it:

- `export_onnx.py` on the base checkpoint gives exactly the ONNX the training
  run exported then: every output identical on 20 crops.
- `quantize.py` calibrated on 500 **COCO** crops (`tools/crops.py`) instead of
  the lab's gives a model that matches the release on its own measurement
  (3000 labelled COCO val2017 crops, `tools/points.py`):

| preset | shipped (lab calibration) | recalibrated on COCO crops |
|---|---|---|
| fewerFalseAlarms | P 0.611, R 0.277, F1 0.381 | P 0.594, R 0.290, F1 0.390 |
| balanced | P 0.473, R 0.372, F1 0.416 | P 0.462, R 0.382, F1 0.418 |
| catchEverything | P 0.275, R 0.496, F1 0.354 | P 0.300, R 0.480, F1 0.369 |
