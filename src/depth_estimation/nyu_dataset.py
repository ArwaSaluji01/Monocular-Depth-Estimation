from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class NYUDepthDataset(Dataset):
    """Reader for the labeled NYU Depth V2 MATLAB/HDF5 dataset."""

    def __init__(
        self,
        mat_path="data/raw/nyu_depth_v2_labeled.mat",
        image_size=(256, 320),
    ):
        self.mat_path = Path(mat_path)
        self.image_size = tuple(image_size)

        if not self.mat_path.is_file():
            raise FileNotFoundError(
                f"NYU Depth V2 file not found: {self.mat_path}\n"
                "Download the labeled dataset and place it at this path."
            )

        if (
            len(self.image_size) != 2
            or any(not isinstance(x, int) or x <= 0 for x in self.image_size)
        ):
            raise ValueError("image_size must be two positive integers.")

        self.file = h5py.File(self.mat_path, "r")

        required = {"images", "depths"}
        missing = required.difference(self.file.keys())

        if missing:
            self.file.close()
            self.file = None
            raise KeyError(f"Missing datasets in MAT file: {sorted(missing)}")

        self.images = self.file["images"]
        self.depths = self.file["depths"]

        if len(self.images) != len(self.depths):
            self.close()
            raise ValueError("RGB and depth sample counts do not match.")

        if len(self.images) == 0:
            self.close()
            raise ValueError("The dataset contains no samples.")

    def __len__(self):
        return len(self.images)

    @staticmethod
    def _normalize_pair(raw_image, raw_depth):
        """Convert common MATLAB/HDF5 layouts into HWC RGB and HW depth."""

        image = np.asarray(raw_image)
        depth = np.asarray(raw_depth, dtype=np.float32)

        if image.ndim != 3 or depth.ndim != 2:
            raise ValueError(
                f"Unexpected sample dimensions: image={image.shape}, "
                f"depth={depth.shape}"
            )

        # MATLAB v7.3 files read through h5py commonly reverse
        # MATLAB's dimensions. NYU images then appear as (3, W, H),
        # while depth maps appear as (W, H).
        if image.shape[0] == 3 and image.shape[1:] == depth.shape:
            image = image.transpose(2, 1, 0)
            depth = depth.T

        # Conventional channel-first RGB: (3, H, W).
        elif image.shape[0] == 3 and image.shape[1:] == depth.shape[::-1]:
            image = image.transpose(1, 2, 0)

        # Channel-last RGB: (H, W, 3).
        elif image.shape[-1] == 3 and image.shape[:2] == depth.shape:
            pass

        elif image.shape[-1] == 3 and image.shape[:2] == depth.shape[::-1]:
            depth = depth.T

        else:
            raise ValueError(
                "Could not align RGB and depth dimensions. "
                f"Image={image.shape}, depth={depth.shape}"
            )

        if image.shape[:2] != depth.shape:
            raise ValueError("RGB and depth spatial dimensions do not match.")

        return image, depth

    def __getitem__(self, index):
        if self.file is None:
            raise RuntimeError("Dataset file is closed.")

        if index < 0 or index >= len(self):
            raise IndexError(index)

        raw_image = self.images[index]
        raw_depth = self.depths[index]

        image, depth = self._normalize_pair(raw_image, raw_depth)

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        depth[~np.isfinite(depth)] = 0
        depth[depth <= 0] = 0

        height, width = self.image_size

        image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )

        depth = cv2.resize(
            depth,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        image_tensor = (
            torch.from_numpy(np.ascontiguousarray(image))
            .permute(2, 0, 1)
            .float()
            / 255.0
        )

        depth_tensor = torch.from_numpy(
            np.ascontiguousarray(depth)
        ).unsqueeze(0).float()

        valid_mask = torch.isfinite(depth_tensor) & (depth_tensor > 0)

        return {
            "image": image_tensor,
            "depth": depth_tensor,
            "valid_mask": valid_mask,
        }

    def close(self):
        if getattr(self, "file", None) is not None:
            self.file.close()
            self.file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()