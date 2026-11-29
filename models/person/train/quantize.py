"""quantize.py <float.onnx> <int8.onnx> <crops-dir> <n>: static int8
quantization, calibrated on n of the 320x192 NV21 crops in crops-dir -- the
camera's own (objectDetect.dump), or tools/crops.py's from COCO.

Calibration decides the scale of every activation, so it has to see the real
input distribution -- NV21 off the VPSS, expanded from BT.601 limited range
with the same 255/219 and 255/224 constants the device uses. Calibrating on
anything else prices the activations for a distribution the camera never
produces.

QDQ format and opset 13, because the TVM step rewrites those Q/DQ pairs into
genuine integer arithmetic with FakeQuantizationToInteger; a different format
would import as float conv with rounding fused on, which is slower than fp32
rather than faster.
"""
import sys, glob, random
import numpy as np
from onnxruntime.quantization import (quantize_static, CalibrationDataReader,
                                      QuantFormat, QuantType, CalibrationMethod)

import onnx

src, dst, cropdir, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
# The size the model was exported at, which the crops must be.
_dims = [d.dim_value for d in onnx.load(src).graph.input[0].type.tensor_type.shape.dim]
H, W = _dims[2], _dims[3]


def nv21(path):
    b = np.fromfile(path, dtype=np.uint8)
    need = W * H * 3 // 2
    if b.size != need:
        sys.exit("quantize: %s is %d bytes, not a %dx%d NV21 crop (%d)"
                 % (path, b.size, W, H, need))
    y = b[:W * H].reshape(H, W).astype(np.float32)
    vu = b[W * H:need].reshape(H // 2, W // 2, 2).astype(np.float32)
    v = np.repeat(np.repeat(vu[..., 0], 2, 0), 2, 1)[:H, :W]
    u = np.repeat(np.repeat(vu[..., 1], 2, 0), 2, 1)[:H, :W]
    ky, kc = 255.0 / 219.0 / 128.0, 255.0 / 224.0 / 128.0
    return np.stack([(y - 16.0) * ky - 1.0, (u - 128.0) * kc,
                     (v - 128.0) * kc], 0)[None].astype(np.float32)


class Reader(CalibrationDataReader):
    def __init__(s, files):
        s.it = iter(files)

    def get_next(s):
        for f in s.it:
            a = nv21(f)
            if a is not None:
                return {"input": a}
        return None


files = sorted(glob.glob(cropdir + "/*.nv21"))
random.Random(3).shuffle(files)
files = files[:n]
if not files:
    sys.exit("quantize: no .nv21 crops in %s" % cropdir)
print("calibrating on %d real crops" % len(files))
quantize_static(src, dst, Reader(files),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                per_channel=True, calibrate_method=CalibrationMethod.Entropy,
                extra_options={"ActivationSymmetric": False})
print("wrote", dst)
