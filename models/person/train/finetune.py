"""Fine-tune the person detector on one camera's own view.

  finetune.py --cam DIR --ckpt base.pt --coco train2017 --ann instances_train2017.json --out DIR

DIR holds the camera's crops and an index.json listing them:
  [{"file": "000001.nv21", "boxes": [[x0, y0, x1, y1], ...]}, ...]
in the crop's own pixels (320x192), empty for a crop with nobody in it. A crop
is either the raw W x H NV21 the camera dumps (objectDetect.dump) or a picture
(JPEG/PNG), resized to W x H.

Two things this has to avoid. With only a few dozen unique people the model will
memorise them, so COCO is mixed back in at a fixed ratio and the learning rate
is an order of magnitude below the one that trained it. And the camera set is
almost all positives, so the empty crops carry weight -- a detector that has
forgotten what a car park with nobody in it looks like is worse than one that
never learnt this view.
"""
import os, sys, json, math, random, argparse, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import importlib.util
spec = importlib.util.spec_from_file_location("th", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py"))
th = importlib.util.module_from_spec(spec); sys.modules["th"] = th; spec.loader.exec_module(th)

class CamSet(Dataset):
    def __init__(s, root, W, H):
        s.root, s.W, s.H = root, W, H
        s.recs = json.load(open(os.path.join(root, "index.json")))
    def __len__(s): return len(s.recs)
    def nv21(s, path):
        """A crop as the camera dumps it (objectDetect.dump): W x H NV21 in
        BT.601 limited range, expanded to the full-range YUV the model trains
        on -- the same constants quantize.py calibrates with."""
        b = np.fromfile(path, dtype=np.uint8)
        y = b[:s.W * s.H].reshape(s.H, s.W).astype(np.float32)
        vu = b[s.W * s.H:s.W * s.H * 3 // 2].reshape(s.H // 2, s.W // 2, 2).astype(np.float32)
        v = np.repeat(np.repeat(vu[..., 0], 2, 0), 2, 1)
        u = np.repeat(np.repeat(vu[..., 1], 2, 0), 2, 1)
        return np.stack([(y - 16.0) * 255.0 / 219.0,
                         (u - 128.0) * 255.0 / 224.0 + 128.0,
                         (v - 128.0) * 255.0 / 224.0 + 128.0], -1)
    def __getitem__(s, i):
        r = s.recs[i]
        path = os.path.join(s.root, r["file"])
        if path.endswith(".nv21"):
            yuv = s.nv21(path)
        else:
            arr = np.asarray(Image.open(path).convert("RGB").resize((s.W, s.H)), dtype=np.float32)
            yuv = (torch.from_numpy(arr) @ th.BT601.T + torch.tensor([0., 128., 128.])).numpy()
        bb = [list(b) for b in r["boxes"]]
        if random.random() < 0.5:
            yuv = yuv[:, ::-1].copy()
            bb = [[s.W-b[2], b[1], s.W-b[0], b[3]] for b in bb]
        t = ((torch.from_numpy(np.ascontiguousarray(yuv)) - 128.0) / 128.0).permute(2, 0, 1)
        return t, torch.tensor(bb, dtype=torch.float32).reshape(-1, 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--coco", required=True); ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=320); ap.add_argument("--h", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--coco-ratio", type=float, default=1.0, dest="coco_ratio")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); random.seed(0)

    cam = CamSet(a.cam, a.w, a.h)
    ncoco = int(len(cam) * a.coco_ratio)
    coco = th.CocoPerson(a.coco, a.ann, a.w, a.h, True, limit=ncoco, crop_frac=0.85)
    ds = torch.utils.data.ConcatDataset([cam, coco])
    print("fine-tune set: %d camera + %d coco = %d" % (len(cam), len(coco), len(ds)), flush=True)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    collate_fn=th.collate, pin_memory=True, drop_last=True, persistent_workers=True)

    ck = torch.load(a.ckpt, map_location="cpu")
    # A checkpoint from before the architecture was recorded is the default
    # one, which is what the shipped model is.
    arch = {"stem": ck.get("stem", "s4"), "fine": bool(ck.get("fine", False))}
    model = th.Det(**arch).to(dev)
    model.load_state_dict(ck["model"])
    print("loaded %s" % a.ckpt, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = len(dl) * a.epochs
    sched = lambda i: 0.5 * (1 + math.cos(math.pi * i / max(1, steps)))
    scaler = torch.amp.GradScaler(dev, enabled=(dev == "cuda"))
    it = 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); agg = {"cls": 0., "box": 0., "n": 0, "pos": 0}
        for imgs, gts in dl:
            for g in opt.param_groups: g["lr"] = a.lr * sched(it)
            imgs = imgs.to(dev, non_blocking=True)
            with torch.amp.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                outs = model(imgs)
            outs = [o.float() for o in outs]
            cls_p, box_p, ctr, st = th.decode(outs, model.strides, dev)
            closs = bloss = 0.0; npos = 0
            for b in range(imgs.shape[0]):
                gt = gts[b].to(dev)
                pos, tgt = th.simota(cls_p[b].detach(), box_p[b].detach(), ctr, st, gt)
                target = torch.zeros_like(cls_p[b])
                if tgt is not None and pos.any():
                    gl, iou = th.giou_loss(box_p[b][pos], gt[tgt])
                    target[pos] = iou.detach().clamp(0, 1)
                    bloss = bloss + gl; npos += int(pos.sum())
                closs = closs + F.binary_cross_entropy_with_logits(
                    cls_p[b], target, reduction="sum") / max(1, int(pos.sum()))
            loss = closs / imgs.shape[0] + 2.0 * (bloss / imgs.shape[0] if npos else 0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); it += 1
            agg["cls"] += float(closs) / imgs.shape[0]; agg["n"] += 1
            agg["box"] += float(bloss) / imgs.shape[0] if npos else 0.0; agg["pos"] += npos
        print("ep %2d/%d  cls %.4f  box %.4f  pos/img %.1f  lr %.2e  %.1f min"
              % (ep+1, a.epochs, agg["cls"]/agg["n"], agg["box"]/agg["n"],
                 agg["pos"]/(agg["n"]*a.bs), opt.param_groups[0]["lr"], (time.time()-t0)/60), flush=True)
        os.makedirs(a.out, exist_ok=True)
        torch.save({"model": model.state_dict(), "wh": [a.w, a.h], **arch}, "%s/final.pt" % a.out)
    print("saved %s/final.pt" % a.out, flush=True)

if __name__ == "__main__":
    main()
