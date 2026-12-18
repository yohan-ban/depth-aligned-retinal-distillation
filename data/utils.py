from torch.utils.data import default_collate


def my_collate(batch):
    samples = [sample for sample in batch if sample is not None]
    if not samples:
        raise RuntimeError("No readable images in batch. Check the manifest and file permissions.")
    return default_collate(samples)
