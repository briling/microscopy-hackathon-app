"""Raw NeXus images paired with registered NumPy segmentation masks."""

from pathlib import Path

import numpy as np

from bmseg.io.nexus import NexusImage
from bmseg.io.utils import numpy_to_png


class NumpyMask:
    """Binary mask using its source image's pixel grid and physical calibration.

    NumPy files do not contain spatial metadata. Equal shape is checked, but
    correct orientation/registration must be ensured by the prediction writer.
    No interpolation, transpose, or probability thresholding is performed here.
    """

    def __init__(self, path: str | Path, source: NexusImage) -> None:
        self.path = Path(path)
        # Skeletonization requires a writable buffer. Copy-on-write mapping
        # supplies one without changing the saved prediction or eagerly copying
        # every mask into RAM when the dataset is constructed.
        mask = np.load(self.path, allow_pickle=False, mmap_mode="c")
        if mask.ndim != 2 or mask.shape != np.asarray(source.image).shape:
            raise ValueError(
                f"Mask {self.path} has shape {mask.shape}; expected {np.asarray(source.image).shape}."
            )
        if mask.dtype != np.bool_ and not np.isin(mask, [0, 1, 255]).all():
            raise ValueError(f"Mask {self.path} must be binary, not a probability map.")
        self.image = mask.astype(bool, copy=False)
        self.x_nm, self.y_nm = source.x_nm, source.y_nm
        self.pixel_width_nm = source.pixel_width_nm
        self.pixel_height_nm = source.pixel_height_nm
        self.height_px, self.width_px = self.image.shape
        self.dtype = self.image.dtype

    def save_png(self, path: str | Path) -> None:
        numpy_to_png(self.image, path)


class PredictionImageDataset:
    """Dictionary interface matching NexusImageDataset, without reading Event2.

    Only *_mask.npy files are annotations; *_prob.npy files and PNGs are ignored.
    A mask named Os80_IIb_05_mask.npy pairs with raw Os80_IIb_05.nxs, by stem/ID
    rather than sorted position. Missing raw partners cannot supply calibration
    and are reported as input errors.
    """

    def __init__(self, data_dir: str | Path, prediction_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.prediction_dir = Path(prediction_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"TEM NeXus folder not found: {self.data_dir}")
        if not self.prediction_dir.is_dir():
            raise FileNotFoundError(
                f"Prediction folder not found: {self.prediction_dir}"
            )
        self.images = {
            int(path.stem.split("_")[2]): NexusImage(path, event=1)
            for path in sorted(self.data_dir.glob("Os80_IIb_??.nxs"))
            if path.is_file()
        }
        by_stem = {
            image.path.stem: (image_id, image)
            for image_id, image in self.images.items()
        }
        self.annotations = {}
        for path in sorted(self.prediction_dir.glob("*_mask.npy")):
            if not path.is_file():
                continue
            stem = path.stem.removesuffix("_mask")
            if stem not in by_stem:
                raise FileNotFoundError(
                    f"No raw NeXus image for prediction {path.name}: expected {stem}.nxs"
                )
            image_id, source = by_stem[stem]
            self.annotations[image_id] = NumpyMask(path, source)
