"""Train candidate H: MobileNetV1-0.25 + FPN-lite + anchor-free head, YUV input.

Recipe follows the one that actually converges at this capacity (from the Tier B/E
spotter work): AdamW lr 2e-3, 3 warmup epochs, cosine, batch 64, SimOTA assigner.
Heavy augmentation is OFF -- the default augmenter (perspective 25 deg, affine
15 deg, brightness/contrast/blur/noise) put two separate runs into a variance
regime they never recovered from. Horizontal flip only, which is not that.

Trained on COCO person. MOT17 is the benchmark and is never trained on.
"""
import os, sys, json, math, random, argparse, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ---------------------------------------------------------------- model
def cbr(i, o, s, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))
def dws(i, o, s):
    return nn.Sequential(
        nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True),
        nn.Conv2d(i, o, 1, 1, 0, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class Backbone(nn.Module):
    """alpha=0.25 MobileNetV1, with a selectable stem.

    stem="s4" reaches stride 4 as two stride-2 convs (candidate H). It buys input
    resolution cheaply, but it also reaches the stride-8 feature map after only a
    few layers, so those features are shallow -- and stride 8 is where small
    people are detected. stem="s2" spends one more stage at high resolution
    before stride 8, which is the hypothesis under test for small-object recall.
    """
    def __init__(s, alpha=0.25, stem="s4", fine=False):
        super().__init__()
        c = lambda x: max(8, int(x * alpha))
        if stem == "s4":
            s.stem = nn.Sequential(cbr(3, c(32), 2), cbr(c(32), c(32), 2)); st0 = 4
            cfg = [(64,1),(128,2),(128,1),(256,2),(256,1),(512,2),(512,1),(512,1)]
        else:
            s.stem = cbr(3, c(32), 2); st0 = 2
            cfg = [(64,1),(128,2),(128,1),(256,2),(256,1),(512,2),(512,1),(512,1),(512,1)]
        prev, layers, stride, last = c(32), [], st0, {}
        for o, stx in cfg:
            layers.append(dws(prev, c(o), stx)); prev = c(o); stride *= stx
            last[stride] = (len(layers) - 1, prev)
        s.body = nn.ModuleList(layers)
        if stem == "s4" and fine:
            # Small people live at fine strides. With a /4 stem the stem output
            # itself is stride 4; tapping it adds a P2 head for a fraction of
            # what a /2 stem costs.
            s.strides = [4, 8, 16]
            s.out = [(-1, c(32))] + [last[k] for k in (8, 16)]
        else:
            s.strides = sorted(last)[-3:]
            s.out = [last[k] for k in s.strides]
    def forward(s, x):
        x = s.stem(x); feats = {-1: x}
        want = {i for i, _ in s.out}
        for i, l in enumerate(s.body):
            x = l(x)
            if i in want: feats[i] = x
        return [feats[i] for i, _ in s.out]

class Head(nn.Module):
    def __init__(s, chans, C=32):
        super().__init__()
        s.lat = nn.ModuleList([nn.Conv2d(c, C, 1, bias=False) for c in chans])
        s.mix = nn.ModuleList([dws(C, C, 1) for _ in chans])
        s.cls = nn.ModuleList([nn.Conv2d(C, 1, 1) for _ in chans])
        s.reg = nn.ModuleList([nn.Conv2d(C, 4, 1) for _ in chans])
        for m in s.cls: nn.init.constant_(m.bias, -4.595)   # prior 0.01
    def forward(s, fs):
        ls = [l(f) for l, f in zip(s.lat, fs)]
        for i in range(len(ls) - 1, 0, -1):
            ls[i-1] = ls[i-1] + F.interpolate(ls[i], size=ls[i-1].shape[-2:], mode="nearest")
        out = []
        for i, l in enumerate(ls):
            m = s.mix[i](l); out += [s.cls[i](m), s.reg[i](m)]
        return out

class Det(nn.Module):
    def __init__(s, alpha=0.25, stem="s4", fine=False):
        super().__init__()
        s.bb = Backbone(alpha, stem, fine); s.hd = Head([c for _, c in s.bb.out]); s.strides = s.bb.strides
    def forward(s, x): return s.hd(s.bb(x))

# ---------------------------------------------------------------- data
BT601 = torch.tensor([[0.299, 0.587, 0.114],
                      [-0.169, -0.331, 0.500],
                      [0.500, -0.419, -0.081]], dtype=torch.float32)

class CocoPerson(Dataset):
    """COCO person, sampled as MOTION CROPS rather than letterboxed full frames.

    At deployment the detector never sees a whole frame: the hardware motion
    detector gives a rect, the VPSS crops it at native resolution and scales only
    that to the model input. On a 2592x1944 camera that is the difference between
    a 160 px person arriving as 16 px (full-frame downscale, 10.1x) and as 102 px
    (400x300 crop, 1.6x).

    So the sampler reproduces the inference-time crop rules: take a person box,
    sometimes merge neighbours the way a motion blob merges people, jitter it
    because a motion box is not a person box, expand by a margin, grow to the
    model aspect, limit magnification, clamp. A minority of samples stay
    full-frame so the model still works ungated.
    """
    def __init__(s, root, ann, W, H, train=True, limit=0, crop_frac=0.85):
        s.root, s.W, s.H, s.train, s.crop_frac = root, W, H, train, crop_frac
        j = json.load(open(ann))
        imgs = {i["id"]: i["file_name"] for i in j["images"]}
        boxes = {}
        for a in j["annotations"]:
            if a["category_id"] != 1 or a.get("iscrowd", 0): continue
            x, y, w, h = a["bbox"]
            boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
        keep = [i for i, bs in boxes.items()
                if any(b[2]-b[0] >= 8 and b[3]-b[1] >= 16 for b in bs)]
        random.Random(0).shuffle(keep)
        s.ids = keep[:limit] if limit else keep
        s.files, s.boxes = imgs, boxes

    def _crop_window(s, W, H, bs, rng):
        seed = bs[rng.randrange(len(bs))]
        u = list(seed); sh = seed[3] - seed[1]
        if rng.random() < 0.5:                      # motion blobs merge neighbours
            for b in bs:
                if b is seed: continue
                if abs((b[0]+b[2])/2 - (seed[0]+seed[2])/2) < 1.5*sh and \
                   abs((b[1]+b[3])/2 - (seed[1]+seed[3])/2) < 1.0*sh:
                    u = [min(u[0],b[0]), min(u[1],b[1]), max(u[2],b[2]), max(u[3],b[3])]
        bw, bh = max(4.0, u[2]-u[0]), max(4.0, u[3]-u[1])
        cx = (u[0]+u[2])/2 + rng.uniform(-0.15, 0.15)*bw    # a motion box is not a person box
        cy = (u[1]+u[3])/2 + rng.uniform(-0.15, 0.15)*bh
        # Crop SCALE is sampled over a wide range on purpose. A fixed small
        # margin matches the deployment geometry but collapses scale diversity:
        # the first crop-trained run put only 22.7% of its people under 40 px
        # against 48.1% for full-frame sampling, and it lost 0.451 -> 0.362 on
        # the 60-100 px band as a direct result. Geometry matching is worth less
        # than seeing people at every size.
        z = rng.uniform(1.6, 8.0)
        cw, ch = bh*z*(s.W/s.H), bh*z
        want = s.W / s.H
        if cw/ch < want: cw = ch*want
        else: ch = cw/want
        if cw < s.W/3.0:                            # do not magnify beyond ~3x
            k = (s.W/3.0)/cw; cw *= k; ch *= k
        cw, ch = min(cw, W), min(ch, H)
        x0 = max(0.0, min(cx-cw/2, W-cw)); y0 = max(0.0, min(cy-ch/2, H-ch))
        return x0, y0, x0+cw, y0+ch

    def __len__(s): return len(s.ids)
    def __getitem__(s, k):
        i = s.ids[k]
        im = Image.open(os.path.join(s.root, s.files[i])).convert("RGB")
        W, H = im.size
        bs = s.boxes.get(i, [])
        rng = random
        if s.train and bs and rng.random() < s.crop_frac:
            x0, y0, x1, y1 = s._crop_window(W, H, bs, rng)
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        im = im.crop((int(x0), int(y0), int(x1), int(y1)))
        cw, ch = max(1, im.size[0]), max(1, im.size[1])
        sc = min(s.W/cw, s.H/ch)
        nw, nh = max(1, int(cw*sc)), max(1, int(ch*sc))
        ox, oy = (s.W-nw)//2, (s.H-nh)//2
        canvas = Image.new("RGB", (s.W, s.H), (114, 114, 114))
        canvas.paste(im.resize((nw, nh), Image.BILINEAR), (ox, oy))
        bb = []
        for b in bs:
            X0, Y0 = max(b[0], x0), max(b[1], y0)
            X1, Y1 = min(b[2], x1), min(b[3], y1)
            if X1 <= X0 or Y1 <= Y0: continue
            area = (b[2]-b[0])*(b[3]-b[1])
            if area <= 0 or (X1-X0)*(Y1-Y0)/area < 0.4: continue   # mostly outside
            nb = [(X0-x0)*sc+ox, (Y0-y0)*sc+oy, (X1-x0)*sc+ox, (Y1-y0)*sc+oy]
            if nb[2]-nb[0] >= 3 and nb[3]-nb[1] >= 6: bb.append(nb)
        arr = np.asarray(canvas, dtype=np.float32)
        if s.train and rng.random() < 0.5:
            arr = arr[:, ::-1].copy()
            bb = [[s.W-b[2], b[1], s.W-b[0], b[3]] for b in bb]
        t = torch.from_numpy(arr)
        t = (t @ BT601.T) + torch.tensor([0., 128., 128.])
        t = ((t - 128.0) / 128.0).permute(2, 0, 1)
        return t, torch.tensor(bb, dtype=torch.float32).reshape(-1, 4)

def collate(b):
    return torch.stack([x[0] for x in b]), [x[1] for x in b]

# ---------------------------------------------------------------- simota
def bbox_iou(a, b, eps=1e-7):
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None] - inter + eps)

@torch.no_grad()
def simota(cls_p, box_p, ctr, strides, gt, topk=10, radius=2.5):
    """SimOTA: the assigner that unstuck this class of model -- a centre-prior
    assigner plateaued at AP50 0.803 and SimOTA took it to 0.89."""
    P = ctr.shape[0]; G = gt.shape[0]
    if G == 0: return torch.zeros(P, dtype=torch.bool, device=ctr.device), None
    inside = ((ctr[:, None, 0] > gt[None, :, 0]) & (ctr[:, None, 0] < gt[None, :, 2]) &
              (ctr[:, None, 1] > gt[None, :, 1]) & (ctr[:, None, 1] < gt[None, :, 3]))
    gcx = (gt[:, 0] + gt[:, 2]) / 2; gcy = (gt[:, 1] + gt[:, 3]) / 2
    r = radius * strides[:, None]
    near = ((ctr[:, None, 0] - gcx[None]).abs() < r) & ((ctr[:, None, 1] - gcy[None]).abs() < r)
    cand = inside | near
    valid = cand.any(1)
    if valid.sum() == 0: return torch.zeros(P, dtype=torch.bool, device=ctr.device), None
    vb, vc, vm = box_p[valid], cls_p[valid], cand[valid]
    iou = bbox_iou(vb, gt).clamp(min=1e-8)
    cls_cost = F.binary_cross_entropy_with_logits(
        vc[:, None].expand(-1, G), torch.ones(vc.shape[0], G, device=vc.device), reduction="none")
    cost = cls_cost + 3.0 * (-torch.log(iou)) + 1e5 * (~vm).float()
    k = min(topk, iou.shape[0])
    dyn = torch.topk(iou, k, dim=0).values.sum(0).int().clamp(min=1)
    match = torch.zeros_like(cost, dtype=torch.bool)
    for g in range(G):
        _, idx = torch.topk(cost[:, g], int(dyn[g]), largest=False)
        match[idx, g] = True
    multi = match.sum(1) > 1
    if multi.any():
        best = cost[multi].argmin(1)
        match[multi] = False
        match[multi.nonzero(as_tuple=True)[0], best] = True
    pos_v = match.any(1)
    pos = torch.zeros(P, dtype=torch.bool, device=ctr.device)
    pos[valid.nonzero(as_tuple=True)[0][pos_v]] = True
    tgt = match[pos_v].float().argmax(1)
    return pos, tgt

def decode(outs, strides, device):
    cls_l, box_l, ctr_l, st_l = [], [], [], []
    for i, s in enumerate(strides):
        c, r = outs[i * 2], outs[i * 2 + 1]
        B, _, Hh, Ww = c.shape
        ys, xs = torch.meshgrid(torch.arange(Hh, device=device),
                                torch.arange(Ww, device=device), indexing="ij")
        cx = (xs.flatten() + 0.5) * s; cy = (ys.flatten() + 0.5) * s
        ltrb = F.relu(r).permute(0, 2, 3, 1).reshape(B, -1, 4) * s
        box = torch.stack([cx[None] - ltrb[..., 0], cy[None] - ltrb[..., 1],
                           cx[None] + ltrb[..., 2], cy[None] + ltrb[..., 3]], -1)
        cls_l.append(c.permute(0, 2, 3, 1).reshape(B, -1))
        box_l.append(box); ctr_l.append(torch.stack([cx, cy], -1))
        st_l.append(torch.full((cx.numel(),), float(s), device=device))
    return torch.cat(cls_l, 1), torch.cat(box_l, 1), torch.cat(ctr_l, 0), torch.cat(st_l, 0)

def giou_loss(p, t, eps=1e-7):
    tl = torch.max(p[:, :2], t[:, :2]); br = torch.min(p[:, 2:], t[:, 2:])
    wh = (br - tl).clamp(min=0); inter = wh[:, 0] * wh[:, 1]
    ap = (p[:, 2]-p[:, 0]).clamp(min=0) * (p[:, 3]-p[:, 1]).clamp(min=0)
    at = (t[:, 2]-t[:, 0]) * (t[:, 3]-t[:, 1])
    u = ap + at - inter; iou = inter / (u + eps)
    ctl = torch.min(p[:, :2], t[:, :2]); cbr = torch.max(p[:, 2:], t[:, 2:])
    cwh = (cbr - ctl).clamp(min=0); c = cwh[:, 0] * cwh[:, 1] + eps
    return (1 - (iou - (c - u) / c)).mean(), iou

# ---------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True); ap.add_argument("--ann", required=True)
    ap.add_argument("--w", type=int, default=320); ap.add_argument("--h", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="ckpt"); ap.add_argument("--stem", default="s4"); ap.add_argument("--fine", action="store_true")
    ap.add_argument("--crop-frac", dest="crop_frac", type=float, default=0.85)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    ds = CocoPerson(a.coco, a.ann, a.w, a.h, True, a.limit, a.crop_frac)
    print("train images: %d" % len(ds), flush=True)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=True)
    model = Det(stem=a.stem, fine=a.fine).to(dev)
    print("params: %d  strides: %s" % (sum(p.numel() for p in model.parameters()), model.strides), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = len(dl) * a.epochs; warm = len(dl) * a.warmup
    sched = lambda i: (i + 1) / max(1, warm) if i < warm else \
        0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm)))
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
            cls_p, box_p, ctr, st = decode(outs, model.strides, dev)
            closs = bloss = 0.0; npos = 0
            for b in range(imgs.shape[0]):
                gt = gts[b].to(dev)
                pos, tgt = simota(cls_p[b].detach(), box_p[b].detach(), ctr, st, gt)
                target = torch.zeros_like(cls_p[b])
                if tgt is not None and pos.any():
                    pb, tb = box_p[b][pos], gt[tgt]
                    gl, iou = giou_loss(pb, tb)
                    target[pos] = iou.detach().clamp(0, 1)
                    bloss = bloss + gl; npos += int(pos.sum())
                closs = closs + F.binary_cross_entropy_with_logits(
                    cls_p[b], target, reduction="sum") / max(1, int(pos.sum()))
            loss = closs / imgs.shape[0] + 2.0 * (bloss / imgs.shape[0] if npos else 0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); it += 1
            agg["cls"] += float(closs) / imgs.shape[0]; agg["n"] += 1
            agg["box"] += float(bloss) / imgs.shape[0] if npos else 0.0; agg["pos"] += npos
        print("ep %2d/%d  cls %.4f  box %.4f  pos/img %.1f  lr %.2e  %.1f min"
              % (ep + 1, a.epochs, agg["cls"]/agg["n"], agg["box"]/agg["n"],
                 agg["pos"]/(agg["n"]*a.bs), opt.param_groups[0]["lr"], (time.time()-t0)/60), flush=True)
        torch.save({"model": model.state_dict(), "ep": ep, "wh": [a.w, a.h],
                    "stem": a.stem, "fine": a.fine}, "%s/last.pt" % a.out)
    torch.save({"model": model.state_dict(), "wh": [a.w, a.h], "stem": a.stem, "fine": a.fine},
               "%s/final.pt" % a.out)
    print("saved %s/final.pt -- export_onnx.py makes it an ONNX" % a.out, flush=True)

if __name__ == "__main__":
    main()
