
from PIL import Image
import torch

from app.ml.transforms import get_train_transforms


def load_specimen_batches(
    specimen,
    batch_size=8,
    transform=None,
):
    """
    Yield image batches belonging to one specimen.

    Images from different specimens are never mixed here.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if transform is None:
        transform = get_train_transforms()

    image_paths = specimen["image_paths"]

    for start in range(0, len(image_paths), batch_size):
        paths = image_paths[start:start + batch_size]
        images = []

        for image_path in paths:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                images.append(transform(image))

        yield torch.stack(images)


def get_specimen_label(specimen):
    return torch.tensor(
        specimen["label"],
        dtype=torch.long,
    )
