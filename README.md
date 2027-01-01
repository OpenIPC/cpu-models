# cpu-models

Detection models that OpenIPC cameras run on their CPU, with majestic's own
int8 engine, and the release that publishes them. The first is the person
detector majestic's object detection uses on cameras without an NPU.

## The person detector

`models/person/model.onnx` is a statically quantized (QDQ) int8 network:
MobileNetV1-0.25 with an FPN-lite head, 66.7k parameters, a 320x192 YUV
input, and boxes at strides 8, 16 and 32. It was trained for majestic on COCO
2017 person boxes and fine-tuned on hard negatives mined from a lab camera's
own crops; while those mined crops were sorted, an Ultralytics YOLO model was
used to find which ones contained a person.

The camera hands it a crop of the motion region at the scale it was trained
for, in NV21; it reports people with a score from 0 to 100. The code that
trained it, and how to fine-tune it on your own camera, are in
`models/person/train/`.

## Trying it on your own pictures

`person-try` runs `person.qnet` on JPEG, PNG or BMP files the way a camera
runs it: 320x192 crops sized for a person of a given height, converted to the
NV21 the camera hands the model, tiled over the whole picture. It prints who
it found and how sure it was. Each release carries it built for ARMv7 (static,
runs on the camera itself) and for x86-64. Its source is `tools/try/`.

```sh
person-try -p 600 pictures/                 # people in every picture, person 600 px tall
person-try -p 600 -s catchEverything -o out/ shot.jpg   # and draw the boxes into out/
person-try -p 600 -v shot.jpg               # every crop: its boxes, best box, peak, time
person-try -p 600 -d crops/ shots/          # every crop as NV21 + index.json, for fine-tuning
person-try -p 600 -P with_people/ -N empty/ # recall and false alarms at all three presets
```

`-p` is how tall a person stands **in these pictures**, in their pixels. On a
camera that is `objectDetect.personPx`, in the main stream's pixels, so scale
it when the pictures are smaller (a snapshot is often the substream's size).
Scores are 0-100 against the thresholds in `person.json` beside the model,
which it reads. It finds the model as `-m FILE`, else `./person.qnet`, else
`/usr/share/majestic/person.qnet` (where firmware installs it).

A picture's score is its best box. `-P`/`-N` is the quickest way to tune a
camera, or to show us where the model fails: a folder of shots with someone
in them and one without, from your own camera, gives the recall and false
alarms of each preset and lists the pictures each one gets wrong. `-d` writes
every crop the model saw in the form `finetune.py` reads, with the model's own
boxes as a first draft of the labels (`models/person/train/README.md`).

A camera only scans where something moved; this scans everywhere, so it finds
what the camera would when the motion is in the right place, and a little
more.

## How fast is it on your camera?

`person-bench-armv7` is one static file with the model inside. Copy it to the
camera's `/tmp` and run it; it takes about 15 seconds and changes nothing:

```sh
./person-bench-armv7
```

It prints how busy the CPU was before the test, its clock to within a few percent, and the time a
crop takes, after checking that the results are the reference ones. Compare the
"cpu" time; "wall" also counts what else the camera was doing. A camera runs
one or more crops each time something moves. Measured with the streamer running:

| | CPU | one crop, cpu |
|---|---|---|
| Hi3516EV300 | Cortex-A7, 880 MHz | 38.8 ms |
| MSC316DM | Cortex-A7, 793 MHz | 43.4 ms |
| XM550 | Cortex-A5 x2, 600 MHz (one used) | 64.7 ms |

## Releases

Published only by the `release` workflow (Actions -> release -> Run workflow,
with a new tag), never by hand. A release carries:

- `person.qnet`: the model as majestic's engine loads it, exported from the
  ONNX by `tools/export_qnet.py`. Releases up to and including the first one
  with a classifier engine shipped `person.pdnet` instead, the older blob
  format (`MAJPDNT1`); the engine reads only `MAJQNET1` now, so majestic
  moves to `.qnet` in the same change that takes this engine;
- `person.json`: the score thresholds behind majestic's three presets, for this
  model, installed beside it:
  - `balanced`: the F1-optimal threshold;
  - `fewerFalseAlarms`: the F0.5 optimum;
  - `catchEverything`: the highest threshold keeping recall at 0.90, else the
    F2 optimum;
- `drum.qnet`: the drum model (`models/drum/`), which reads one drum of a
  utility meter's odometer, a 20x32 luma crop in and 20 half steps of a digit
  out. Its host and ARMv7 NEON engines are checked against the reference bit
  for bit, input and every logit, on 400 crops cut from the same COCO images
  (`tools/meters/drum_crops.py`), and against each other byte for byte;
- `person-bench-armv7`: the speed test above;
- `person-try-armv7` and `person-try-x86_64`: the tool above, static;
- `points.md`: what each preset achieves; and `SHA256SUMS`.

## Building

```sh
pip install -r requirements.txt               # Python 3.11
sudo apt-get install gcc-arm-linux-gnueabihf qemu-user-static
bash scripts/build.sh [out]
```

`scripts/build.sh` is the whole build, the same here and in the workflow. It:

1. fetches COCO val2017 and its annotations, hash-checked (`coco.txt`);
2. exports the blob;
3. builds the engine (`engine/qnet.c`) for the host and for ARMv7 with NEON,
   the camera's path;
4. checks both against `tools/qref.py`, the model's arithmetic written out in
   numpy. On 40 crops, every value of all six head maps must be identical,
   and the ARM build, run under qemu-arm, must find exactly the host's boxes
   on all 3000 crops;
5. measures the presets: `tools/crops.py` cuts 3000 labelled 320x192 crops
   from COCO val2017 in the camera's geometry, 2000 around a person and 1000
   with nobody in them, and `tools/points.py` scores the engine's detections
   on them.

A build of one commit is byte-identical anywhere.

`engine/` is the engine majestic carries; a change to it lands here and there
together.

### Ingenic T31

On a T31N the engine uses the chip's 128-bit SIMD unit (MXU2,
`engine/qnet_mxu2.h`): 25 ms a crop on a 1.4 GHz T31N, against 177 ms in plain
C. A T31L has the unit too: 40 ms against 282 at 1 GHz, on a kernel that lets
programs use it there (OpenIPC/linux#988). The engine asks at run time, so one
build serves every T31, and runs plain C where the unit is missing or the
kernel refuses it. Asking reads the kernel's records through `/proc/kallsyms`
and `/dev/mem`, so it needs root; without it, plain C runs.

The release build does not cover this path. `tools/mxu2_check.c` does, on the
camera: every value of every layer against plain C, and both times.

## License

MIT.
