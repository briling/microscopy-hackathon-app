"""Post-processing of a membrane probability map: keep confident, long, band-shaped segments."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology


def postprocess(prob, wpx, p):
    """Keep confident, long, band-shaped segments."""
    m = filters.apply_hysteresis_threshold(prob, p.lo, p.hi)
    lab = measure.label(m, connectivity=2)
    if lab.max() == 0:
        return m
    ids = np.arange(1, lab.max() + 1)
    length = ndi.sum(morphology.skeletonize(m), lab, ids) * wpx
    width = ndi.sum(m, lab, ids) * wpx ** 2 / np.maximum(length, 1e-6)
    keep = np.zeros(lab.max() + 1, bool)
    keep[1:] = (length >= p.min_len_nm) & (length / np.maximum(width, 1e-6) >= p.min_elong)
    return keep[lab]
