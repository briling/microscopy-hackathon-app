import numpy as np
from PIL import Image
from pathlib import Path


def numpy_to_png(image: np.ndarray, path: str | Path, fmt: str = "PNG") -> None:
    Image.fromarray(image).save(path)
