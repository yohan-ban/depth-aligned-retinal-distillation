import os

from .fundus import FundusCSVDataset
from .transform import get_test_transform, get_train_transform


def get_dataset(dataset_name, split="train", image_size=224, rrc_scale=(0.4, 1.0), color_aug=True):
    if dataset_name != "fundus":
        raise ValueError("This release supports the fundus dataset")
    transform = (get_train_transform(image_size, rrc_scale, color_aug)
                 if split == "train" else get_test_transform(image_size))
    dataset = FundusCSVDataset(
        os.environ.get("FUNDUS_CSV", "datasets/fundus.csv"), split, transform,
        n_val=int(os.environ.get("FUNDUS_NVAL", "5000")),
    )
    return dataset if split == "train" else [dataset]
