"""export_onnx.py <ckpt.pt> <out.onnx>: a checkpoint from train.py or
finetune.py as the float ONNX quantize.py takes.

The input is named `input`, 1x3xHxW at the size the checkpoint was trained
for, already in the model's own range: YUV, each channel (v - 128) / 128.
The outputs are the heads, cls and reg per stride, as the engine reads them.
Opset 13, the one quantize.py's QDQ output and tools/export_qnet.py expect.
The checkpoint's architecture (stem, fine) is read from it; one written
before that was recorded is the default architecture.
"""
import importlib.util
import os
import sys

import torch

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("th", os.path.join(here, "train.py"))
th = importlib.util.module_from_spec(spec)
sys.modules["th"] = th
spec.loader.exec_module(th)


def main(ckpt, out):
    ck = torch.load(ckpt, map_location="cpu")
    w, h = ck.get("wh", [320, 192])
    model = th.Det(stem=ck.get("stem", "s4"), fine=bool(ck.get("fine", False)))
    # tools/export_qnet.py, and so the engine, decode the three heads as
    # strides 8, 16 and 32, in that order. A model with other strides (the
    # --fine variant's 4, 8, 16) would export, load, and put every box in the
    # wrong place, so it is refused here instead.
    if list(model.strides) != [8, 16, 32]:
        sys.exit("export_onnx: heads at strides %s; the engine decodes 8, 16, 32 only"
                 % list(model.strides))
    model.load_state_dict(ck["model"])
    model.eval()
    x = torch.zeros(1, 3, h, w)
    kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
    torch.onnx.export(model, x, out, input_names=["input"], opset_version=13,
                      do_constant_folding=True, **kw)
    print("wrote %s (%dx%d)" % (out, w, h))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: export_onnx.py <ckpt.pt> <out.onnx>")
    main(sys.argv[1], sys.argv[2])
