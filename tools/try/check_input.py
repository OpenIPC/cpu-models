# check_input.py <dump-dir> <max-diff>
#
# person-try -d writes every crop the model saw, named for where in which
# picture it was cut. This cuts the same crops the way tools/crops.py does --
# OpenCV's INTER_AREA, then crops.py's own NV21 conversion -- and compares
# them sample for sample. Give it lossless pictures (PNG), so that two JPEG
# decoders' rounding is not what gets measured. Fails if any sample differs
# by more than max-diff.
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import crops  # noqa: E402  (tools/crops.py: W, H and nv21())


def main(dump_dir, max_diff):
    recs = json.load(open(os.path.join(dump_dir, "index.json")))
    worst, total, equal = 0, 0, 0
    pics = {}
    for r in recs:
        m = re.search(r"_(\d+)x(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.nv21$", r["file"])
        w, h, x0, y0, cw, ch = (int(v) for v in m.groups())
        assert (w, h) == (crops.W, crops.H)
        if r["from"] not in pics:
            pics[r["from"]] = cv2.imread(r["from"])
        crop = pics[r["from"]][y0:y0 + ch, x0:x0 + cw]
        rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (w, h),
                         interpolation=cv2.INTER_AREA).astype(np.float32)
        y, vu = crops.nv21(rgb)
        want = np.concatenate([y.ravel(), vu.ravel()])
        got = np.fromfile(os.path.join(dump_dir, r["file"]), np.uint8)
        d = np.abs(got.astype(int) - want.astype(int))
        worst = max(worst, int(d.max()))
        total += d.size
        equal += int((d == 0).sum())
    print("check_input: %d crops, %.4f of samples identical, worst %d" % (
        len(recs), equal / max(1, total), worst))
    if worst > max_diff:
        sys.exit("check_input: a sample differs by %d, more than %d" % (worst, max_diff))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
