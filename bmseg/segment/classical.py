"""Classical baseline for basal-lamina segmentation (MLM challenge 1.12): bmseg.segment.classical

Input: numpy arrays (2-D grey image + pixel size in nm). Output: boolean mask on the same grid.
Approach: ilastik-style pixel classifier (multi-scale filter features + random forest), computed at a
common physical pixel size, then shape post-processing that keeps long, smooth, band-like segments.

Usage (images: list of 2-D uint8 arrays, px_nm: list of pixel sizes in nm, masks: list of bool arrays):

    from bmseg.segment.classical import BMBaseline, Params
    from bmseg.evaluate import centreline_f1
    model = BMBaseline(Params()).fit(train_images, train_px_nm, train_masks)
    mask, prob = model.predict(test_image, test_px_nm)      # both on the input image's grid
    f1, precision, recall = centreline_f1(mask, test_mask, test_px_nm)

3-fold CV on the 9 annotated TEM images (see bmseg.evaluate; folds 05/11/17, 28/26/44, 38/39/46), thresholds
tuned on a validation image inside each fold, centre-line tolerance 60 nm:
    v1  random forest, multi-scale features                     F1 0.21  P 0.15  R 0.52
    v2  + anatomical context (distance to air / dark bodies)    F1 0.26  P 0.18  R 0.49
    v3  + 40 % of negatives from a 100-500 nm ring (default)    F1 0.27  P 0.21  R 0.48
    tried, rejected: negatives from tissue only (F1 0.16), auto-context (worse on 6 of 6 scored images)
Runtime on a 4-core machine: ~80 s to train on 6 images, 5-15 s per image to predict, ~9 min for the CV.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, feature, filters, transform
from sklearn.ensemble import RandomForestClassifier

from bmseg.postprocess import postprocess


@dataclass
class Params:
    work_px_nm: float = 8.0                                   # common working pixel size (downsample only)
    clahe_tile_nm: float = 2000.0                             # local contrast normalisation window
    feature_sigmas_nm: tuple = (16, 32, 64, 128, 256, 512)    # from membrane edges up to tissue context
    n_trees: int = 100
    max_depth: int = 16
    samples_per_image: int = 60000                            # pixels drawn per training image
    pos_fraction: float = 0.3                                 # share of basal-lamina pixels in the sample
    prob_smooth_nm: float = 16.0
    hi: float = 0.6                                           # hysteresis seeds (tuned, nested CV)
    lo: float = 0.4                                           # hysteresis growth (tuned, nested CV)
    min_len_nm: float = 3000.0                                # shortest kept segment (tuned, nested CV)
    min_elong: float = 3.0                                    # length / mean width
    seed: int = 0
    context: bool = True                                      # add anatomical-context features
    context_sigma_nm: float = 250.0                           # smoothing for air / dark-body maps
    context_clip_nm: float = 3000.0                           # distances beyond this carry no information
    neg_tissue_only: bool = False                             # True: no air negatives (tested: worse, F1 0.16)
    neg_ring_fraction: float = 0.4                            # share of negatives taken near the membrane
    neg_ring_nm: tuple = (100.0, 500.0)                       # "near": this distance band around the mask


def _prepare(img, px_nm, p):
    scale = min(1.0, px_nm / p.work_px_nm)
    x = img.astype(np.float32) / 255.0
    if scale < 1.0:
        x = transform.rescale(x, scale, anti_aliasing=True, preserve_range=True)
    wpx = px_nm / scale
    x = exposure.equalize_adapthist(x, kernel_size=max(8, int(round(p.clahe_tile_nm / wpx))))
    return x.astype(np.float32), wpx, scale


def features(img, px_nm, p=Params(), return_air=False):
    """Multi-scale features at physical scales. Returns (H', W', F) array, working px size, scale
    (and the air-space mask on the working grid if return_air)."""
    x, wpx, scale = _prepare(img, px_nm, p)
    sig = [s / wpx for s in p.feature_sigmas_nm]
    f = feature.multiscale_basic_features(x, intensity=True, edges=True, texture=True,
                                          sigma_min=min(sig), sigma_max=max(sig), num_sigma=len(sig))
    # local texture: the basal lamina is smoother (lower local variance) than cytoplasm
    extra = []
    for s in sig[:4]:
        m = filters.gaussian(x, s); v = filters.gaussian(x * x, s) - m * m
        extra.append(np.sqrt(np.maximum(v, 0)))
    air = air_mask(x, wpx, p)
    if p.context:
        extra += context_features(x, wpx, p, air)
    f = np.concatenate([f, np.stack(extra, -1)], -1).astype(np.float32)
    return (f, wpx, scale, air) if return_air else (f, wpx, scale)


def air_mask(x, wpx, p):
    """Alveolar air space: large, bright, smooth regions (> 1 um^2) on the context-smoothed image."""
    ctx = filters.gaussian(x, p.context_sigma_nm / wpx)
    return _remove_small(ctx > filters.threshold_otsu(ctx), int(1e6 / wpx ** 2))


def _remove_small(mask, min_px):
    """Drop 4-connected regions of min_px pixels or fewer. Reproduces exactly what
    skimage 0.26's remove_small_objects(mask, min_size) did in the published CV run,
    without its deprecation warning."""
    lab, n = ndi.label(mask)                      # 4-connectivity, as skimage's default
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes > min_px
    keep[0] = False
    return keep[lab]


def context_features(x, wpx, p, air=None):
    """Anatomical context: in the lung the basal lamina sits in the thin blood-air barrier, between the
    alveolar air space (bright, empty) and the capillary lumen (dark erythrocytes) or other cells.
    Distances to both, in nm, let the classifier reject look-alike bands deep inside cells."""
    ctx = filters.gaussian(x, p.context_sigma_nm / wpx)
    if air is None:
        air = air_mask(x, wpx, p)
    tissue = ~air
    dark = ctx < np.quantile(ctx[tissue], 0.10) if tissue.any() else np.zeros_like(air)
    dark = _remove_small(dark, int(2.5e5 / wpx ** 2))                             # keep > 0.25 um^2
    c = p.context_clip_nm
    d_air = np.minimum(ndi.distance_transform_edt(~air) * wpx, c) / c if air.any() else np.ones_like(x)
    d_dark = np.minimum(ndi.distance_transform_edt(~dark) * wpx, c) / c if dark.any() else np.ones_like(x)
    return [d_air, d_dark]


class BMBaseline:
    def __init__(self, p: Params = Params()):
        self.p = p
        self.rf = RandomForestClassifier(n_estimators=p.n_trees, max_depth=p.max_depth, n_jobs=-1,
                                         class_weight="balanced_subsample", random_state=p.seed)

    def fit(self, images, px_sizes, masks):
        rng = np.random.default_rng(self.p.seed)
        X, y = [], []
        for img, px, m in zip(images, px_sizes, masks):
            f, wpx, scale, air = features(img, px, self.p, return_air=True)
            mm = transform.resize(m.astype(np.float32), f.shape[:2], order=0) > 0.5
            pos = np.flatnonzero(mm)
            n_pos = min(len(pos), int(self.p.samples_per_image * self.p.pos_fraction))
            n_neg = self.p.samples_per_image - n_pos
            idx = [rng.choice(pos, n_pos, replace=False)]
            idx += self._sample_negatives(mm, air, wpx, n_neg, rng)
            idx = np.concatenate(idx)
            X.append(f.reshape(-1, f.shape[-1])[idx]); y.append(mm.ravel()[idx])
        self.rf.fit(np.concatenate(X), np.concatenate(y))
        return self

    def _sample_negatives(self, mm, air, wpx, n, rng):
        """Hard-negative sampling: most "not membrane" pixels are trivially empty air. Draw negatives
        from tissue only, and a fixed share from a ring around the membrane, where the confusing
        look-alikes (cell membranes, cytoplasm next to the lamina) are."""
        p = self.p
        neg = ~mm & ~air if p.neg_tissue_only else ~mm
        d = ndi.distance_transform_edt(~mm) * wpx
        ring = neg & (d >= p.neg_ring_nm[0]) & (d <= p.neg_ring_nm[1])
        ring_ids, other_ids = np.flatnonzero(ring), np.flatnonzero(neg & ~ring)
        n_ring = min(len(ring_ids), int(n * p.neg_ring_fraction))
        n_other = min(len(other_ids), n - n_ring)
        out = [rng.choice(ring_ids, n_ring, replace=False), rng.choice(other_ids, n_other, replace=False)]
        short = n - n_ring - n_other                      # tiny tissue area: top up from anywhere
        if short > 0:
            out.append(rng.choice(np.flatnonzero(~mm), short, replace=False))
        return out

    def predict_proba(self, img, px_nm):
        f, wpx, scale = features(img, px_nm, self.p)
        prob = self.rf.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].reshape(f.shape[:2])
        return filters.gaussian(prob, self.p.prob_smooth_nm / wpx), wpx, scale

    def predict(self, img, px_nm):
        prob, wpx, scale = self.predict_proba(img, px_nm)
        m = postprocess(prob, wpx, self.p)
        if scale < 1.0:
            m = transform.resize(m.astype(np.float32), img.shape, order=0) > 0.5
            prob = transform.resize(prob, img.shape, order=1)
        return m, prob


class AutoContextBaseline:
    """Two-stage random forest (ilastik's "auto-context"). EXPERIMENT, not the default.

    Tested 15 Dec with the 3-fold CV: worse than BMBaseline on the 6 images scored before it was
    stopped (e.g. image 26: F1 0.15 vs 0.48, image 28: 0.28 vs 0.35). With only 6 training images,
    the out-of-fold stage-1 maps come from 3-image models and are too poor for stage 2 to learn
    shape from. Kept for when more annotations exist: run_cv.py --model autocontext.

    Stage 1 is the BMBaseline pixel classifier. Stage 2 sees the same features plus stage 1's
    probability map smoothed at several scales and its line-ness, so it can learn shape: a long,
    continuous line of high probability versus scattered patches. Stage 2 is trained on
    out-of-fold stage-1 maps (images split into `inner_folds` groups), never on maps that stage 1
    produced for its own training images, which would be over-confident.
    """

    context_scales_nm = (0.0, 32.0, 64.0, 128.0, 256.0)

    def __init__(self, p: Params = Params(), inner_folds: int = 2):
        self.p, self.inner_folds = p, inner_folds
        self.stage1 = BMBaseline(p)
        self.stage2 = BMBaseline(p)

    def _prob_features(self, prob, wpx):
        out = [prob if s == 0 else filters.gaussian(prob, s / wpx) for s in self.context_scales_nm]
        out.append(filters.sato(prob, sigmas=[32.0 / wpx, 64.0 / wpx], black_ridges=False))
        return np.stack(out, -1).astype(np.float32)

    def _rf_proba(self, rf, f):
        return rf.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].reshape(f.shape[:2])

    def fit(self, images, px_sizes, masks):
        rng = np.random.default_rng(self.p.seed)
        cache = []                                          # features computed once per image
        for img, px, m in zip(images, px_sizes, masks):
            f, wpx, scale, air = features(img, px, self.p, return_air=True)
            mm = transform.resize(m.astype(np.float32), f.shape[:2], order=0) > 0.5
            cache.append((f, wpx, air, mm))
        samples = [self._sample(c, rng) for c in cache]     # same pixels for both stages

        def train(rf, items, extra=None):
            X = [cache[i][0].reshape(-1, cache[i][0].shape[-1])[samples[i]] for i in items]
            if extra is not None:
                X = [np.concatenate([x, extra[i].reshape(-1, extra[i].shape[-1])[samples[i]]], 1)
                     for x, i in zip(X, items)]
            y = [cache[i][3].ravel()[samples[i]] for i in items]
            rf.fit(np.concatenate(X), np.concatenate(y))

        # out-of-fold stage-1 maps: groups alternate along pixel size, so each mixes magnifications
        order = sorted(range(len(cache)), key=lambda i: cache[i][1])
        groups = [order[k::self.inner_folds] for k in range(self.inner_folds)]
        pf = {}
        for g in groups:
            rest = [i for i in order if i not in g]
            inner = BMBaseline(self.p)
            train(inner.rf, rest)
            for i in g:
                prob = filters.gaussian(self._rf_proba(inner.rf, cache[i][0]), self.p.prob_smooth_nm / cache[i][1])
                pf[i] = self._prob_features(prob, cache[i][1])
        train(self.stage1.rf, order)
        train(self.stage2.rf, order, extra=pf)
        return self

    def _sample(self, c, rng):
        f, wpx, air, mm = c
        pos = np.flatnonzero(mm)
        n_pos = min(len(pos), int(self.p.samples_per_image * self.p.pos_fraction))
        idx = [rng.choice(pos, n_pos, replace=False)]
        idx += self.stage1._sample_negatives(mm, air, wpx, self.p.samples_per_image - n_pos, rng)
        return np.concatenate(idx)

    def predict_proba(self, img, px_nm):
        f, wpx, scale = features(img, px_nm, self.p)
        p1 = filters.gaussian(self._rf_proba(self.stage1.rf, f), self.p.prob_smooth_nm / wpx)
        f2 = np.concatenate([f, self._prob_features(p1, wpx)], -1)
        prob = self._rf_proba(self.stage2.rf, f2)
        return filters.gaussian(prob, self.p.prob_smooth_nm / wpx), wpx, scale

    def predict(self, img, px_nm):
        prob, wpx, scale = self.predict_proba(img, px_nm)
        m = postprocess(prob, wpx, self.p)
        if scale < 1.0:
            m = transform.resize(m.astype(np.float32), img.shape, order=0) > 0.5
            prob = transform.resize(prob, img.shape, order=1)
        return m, prob
