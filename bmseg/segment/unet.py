"""U-Net for basal-lamina segmentation (MLM challenge 1.12): bmseg.segment.unet

Same interface as the classical model, so it runs through the same cross-validation:

    model = UNetModel(UNetParams()).fit(images, px_nm, masks)
    mask, prob = model.predict(image, px_nm)              # on the input image's grid

Design, and why:
* Input = 3 channels on the classical model's common 8 nm grid with CLAHE: the image, plus the two
  anatomical-context maps (distance to air space, distance to dark bodies). Three channels also fit
  an ImageNet-pretrained encoder without changing its first layer.
* ResNet18 encoder pretrained on ImageNet: with 6 training images, pretrained edge/texture filters
  matter more than depth. Small enough to train on a laptop CPU (~1 s per batch of 8 x 256 px).
* Patches of 256 px (~2 um at 8 nm) sampled 60 % around membrane pixels and 40 % anywhere in tissue,
  with flips, 90-degree rotations, brightness/contrast/gamma jitter and a random zoom of 0.8-1.25
  (the zoom makes the model robust to the three magnifications in the data).
* Loss = BCE + soft Dice: the membrane is 1-4 % of the pixels; Dice keeps the thin class from being
  ignored.
* Prediction by overlapping tiles blended with a smooth window (no seams), then the same
  post-processing as the classical model (hysteresis + shape filter), tuned on a validation image.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from skimage import filters, transform

from bmseg.postprocess import postprocess
from bmseg.segment.classical import Params as ClassicalParams
from bmseg.segment.classical import _prepare, air_mask, context_features


@dataclass
class UNetParams(ClassicalParams):
    encoder: str = "resnet18"
    pretrained: bool = True
    patch: int = 256
    batch: int = 8
    steps: int = 800                 # optimiser steps per fit (~15 min on 4 CPU cores)
    lr: float = 1e-3
    pos_patch_fraction: float = 0.6
    zoom: tuple = (0.8, 1.25)
    tile_stride: int = 192           # prediction tiles overlap by 64 px
    hi: float = 0.5
    lo: float = 0.3
    min_len_nm: float = 1000.0
    verbose: bool = True


def _build_net(p: UNetParams):
    import segmentation_models_pytorch as smp
    net = smp.Unet(p.encoder, encoder_weights=None, in_channels=3, classes=1)
    if p.pretrained:
        try:                                     # torchvision weights: one plain download, cached
            import torchvision
            w = getattr(torchvision.models, "ResNet18_Weights" if p.encoder == "resnet18" else "ResNet34_Weights")
            sd = getattr(torchvision.models, p.encoder)(weights=w.IMAGENET1K_V1).state_dict()
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            net.encoder.load_state_dict(sd, strict=False)
        except Exception as e:                   # offline: train from scratch rather than fail
            print(f"warning: no pretrained weights ({e.__class__.__name__}); training from scratch")
    return net


class UNetModel:
    refit_after_tuning = False      # CV: tune on the validation image, then test this same model

    def __init__(self, p: UNetParams | None = None):
        self.p = p if p is not None else UNetParams()
        if not isinstance(self.p, UNetParams):   # the CV may pass classical Params
            self.p = UNetParams(**{k: v for k, v in vars(self.p).items() if k in UNetParams.__dataclass_fields__})
        torch.set_num_threads(os.cpu_count() or 4)
        torch.manual_seed(self.p.seed)
        self.net = _build_net(self.p)

    # ---------- input ----------
    def _inputs(self, img, px_nm):
        x, wpx, scale = _prepare(img, px_nm, self.p)
        air = air_mask(x, wpx, self.p)
        d_air, d_dark = context_features(x, wpx, self.p, air)
        chans = np.stack([(x - 0.5) / 0.25, (d_air - 0.5) / 0.25, (d_dark - 0.5) / 0.25]).astype(np.float32)
        return chans, wpx, scale, air

    # ---------- training ----------
    def fit(self, images, px_sizes, masks):
        p, rng = self.p, np.random.default_rng(self.p.seed)
        data = []
        for img, px, m in zip(images, px_sizes, masks):
            c, wpx, scale, air = self._inputs(img, px)
            mm = transform.resize(m.astype(np.float32), c.shape[1:], order=0) > 0.5
            pad = int(p.patch * p.zoom[1]) // 2 + 1
            c = np.pad(c, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
            mm = np.pad(mm, pad, mode="constant")
            tissue = np.pad(~air, pad, mode="constant")
            data.append((c, mm.astype(np.float32), np.argwhere(mm), np.argwhere(tissue[::4, ::4]) * 4, pad))
        opt = torch.optim.AdamW(self.net.parameters(), lr=p.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=p.lr, total_steps=p.steps, pct_start=0.1)
        self.net.train()
        t0 = time.time()
        for step in range(p.steps):
            xb, yb = self._batch(data, rng)
            logits = self.net(xb)
            prob = torch.sigmoid(logits)
            inter = (prob * yb).sum((1, 2, 3))
            dice = 1 - (2 * inter + 1) / (prob.sum((1, 2, 3)) + yb.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, yb) + dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if p.verbose and (step + 1) % 100 == 0:
                print(f"    step {step + 1}/{p.steps}  loss {loss.item():.3f}  ({time.time() - t0:.0f} s)", flush=True)
        return self

    def _batch(self, data, rng):
        p = self.p
        xs, ys = [], []
        for _ in range(p.batch):
            c, mm, pos, tis, pad = data[rng.integers(len(data))]
            z = rng.uniform(*p.zoom)
            size = int(round(p.patch * z)); h = size // 2
            pts = pos if (rng.random() < p.pos_patch_fraction and len(pos)) else tis
            cy, cx = pts[rng.integers(len(pts))] + rng.integers(-h // 2, h // 2 + 1, 2)
            cy = int(np.clip(cy, h, c.shape[1] - h - 1)); cx = int(np.clip(cx, h, c.shape[2] - h - 1))
            xc = torch.from_numpy(c[:, cy - h:cy - h + size, cx - h:cx - h + size].copy())
            yc = torch.from_numpy(mm[None, cy - h:cy - h + size, cx - h:cx - h + size].copy())
            xc = F.interpolate(xc[None], size=(p.patch, p.patch), mode="bilinear", align_corners=False)[0]
            yc = (F.interpolate(yc[None], size=(p.patch, p.patch), mode="bilinear", align_corners=False)[0] > 0.5).float()
            k = int(rng.integers(4))
            xc, yc = torch.rot90(xc, k, (1, 2)), torch.rot90(yc, k, (1, 2))
            if rng.random() < 0.5:
                xc, yc = xc.flip(2), yc.flip(2)
            # photometric jitter on the image channel only
            g = xc[0] * 0.25 + 0.5
            g = (g.clamp(0, 1) ** rng.uniform(0.8, 1.25)) * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08)
            xc[0] = (g - 0.5) / 0.25
            xs.append(xc); ys.append(yc)
        return torch.stack(xs), torch.stack(ys)

    # ---------- prediction ----------
    @torch.no_grad()
    def _predict_map(self, chans):
        p = self.p
        self.net.eval()
        C, H, W = chans.shape
        t, s = p.patch, p.tile_stride
        Hp, Wp = max(H, t), max(W, t)
        Hp += (-(Hp - t)) % s; Wp += (-(Wp - t)) % s
        x = np.pad(chans, ((0, 0), (0, Hp - H), (0, Wp - W)), mode="reflect")
        win = np.outer(np.hanning(t + 2)[1:-1], np.hanning(t + 2)[1:-1]).astype(np.float32) + 1e-3
        acc = np.zeros((Hp, Wp), np.float32); wsum = np.zeros_like(acc)
        coords = [(y, x0) for y in range(0, Hp - t + 1, s) for x0 in range(0, Wp - t + 1, s)]
        for i in range(0, len(coords), 16):
            chunk = coords[i:i + 16]
            xb = torch.from_numpy(np.stack([x[:, y:y + t, x0:x0 + t] for y, x0 in chunk]))
            pr = torch.sigmoid(self.net(xb))[:, 0].numpy()
            for (y, x0), q in zip(chunk, pr):
                acc[y:y + t, x0:x0 + t] += q * win; wsum[y:y + t, x0:x0 + t] += win
        return (acc / wsum)[:H, :W]

    def predict_proba(self, img, px_nm):
        chans, wpx, scale, _ = self._inputs(img, px_nm)
        prob = self._predict_map(chans)
        return filters.gaussian(prob, self.p.prob_smooth_nm / wpx), wpx, scale

    def predict(self, img, px_nm):
        prob, wpx, scale = self.predict_proba(img, px_nm)
        m = postprocess(prob, wpx, self.p)
        if scale < 1.0:
            m = transform.resize(m.astype(np.float32), img.shape, order=0) > 0.5
            prob = transform.resize(prob, img.shape, order=1)
        return m, prob

    def save(self, path):
        torch.save({"state_dict": self.net.state_dict(), "params": vars(self.p)}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        params = UNetParams(**ck["params"])
        m = cls(replace(params, pretrained=False))
        m.net.load_state_dict(ck["state_dict"])
        m.p = params
        return m
