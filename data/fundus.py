"""Unlabeled images, with the final n_val rows reserved for validation."""
import csv
import logging
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class FundusCSVDataset(Dataset):
    dataset_name = "fundus"

    def __init__(self, csv_path, split, transform=None, n_val=5000):
        if split not in ("train", "val"):
            raise ValueError("Expected train or val")
        manifest = Path(csv_path).expanduser().resolve()
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "image_path" not in (reader.fieldnames or []):
                raise ValueError("CSV must have an image_path column")
            paths = []
            for row in reader:
                path = row.get("image_path")
                if not path or not path.strip():
                    raise ValueError(f"Missing image_path on line {reader.line_num}")
                paths.append(path)
        if not 0 < n_val < len(paths):
            raise ValueError(f"FUNDUS_NVAL must be between 1 and {len(paths) - 1}")
        self.samples = paths[-n_val:] if split == "val" else paths[:-n_val]
        self.root = manifest.parent
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        try:
            with Image.open(self.root / self.samples[index]) as img:
                image = img.convert("RGB")
        except OSError:
            logging.warning("Skipping unreadable image at index %d", index)
            return None
        if self.transform is not None:
            image = self.transform(image)
        return image, 0, self.dataset_name
