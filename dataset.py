import argparse
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import make_grid, save_image

import config
from utils import denormalize_to_01


IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")


def build_celeba_transform() -> transforms.Compose:
    """Return the mandatory CelebA preprocessing pipeline for 64x64 training."""
    return transforms.Compose(
        [
            transforms.CenterCrop(178),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )





class CelebAAlignedDataset(Dataset):
    """Dataset for aligned CelebA images without labels/attributes."""

    def __init__(
        self,
        data_root: Path | str,
        transform: Optional[transforms.Compose] = None,
        max_images: Optional[int] = None,
    ) -> None:
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.data_root}")

        self.transform = transform if transform is not None else build_celeba_transform()
        self.image_paths = self._collect_images(self.data_root)
        if not self.image_paths:
            raise RuntimeError(
                f"No images found in {self.data_root}. Supported extensions: {IMAGE_EXTENSIONS}"
            )

        if max_images is not None:
            if max_images <= 0:
                raise ValueError("max_images must be a positive integer when provided.")
            self.image_paths = self.image_paths[:max_images]

    @staticmethod
    def _collect_images(root: Path) -> List[Path]:
        image_paths: List[Path] = []
        for extension in IMAGE_EXTENSIONS:
            image_paths.extend(root.rglob(f"*{extension}"))
            image_paths.extend(root.rglob(f"*{extension.upper()}"))
        return sorted(set(image_paths))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tensor:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image)
        return image_tensor


def create_dataloader(
    data_root: Optional[str] = None,
    batch_size: Optional[int] = None,
    image_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    shuffle: bool = True,
    drop_last: bool = True,
    max_images: Optional[int] = None,
) -> DataLoader:
    """Create the CelebA dataloader using config defaults where not provided."""
    resolved_data_root = data_root or config.DATA_ROOT
    resolved_batch_size = batch_size if batch_size is not None else config.BATCH_SIZE
    resolved_num_workers = num_workers if num_workers is not None else config.NUM_WORKERS
    resolved_image_size = image_size if image_size is not None else config.IMAGE_SIZE

    if resolved_image_size != 64:
        raise ValueError(
            f"This project phase expects IMAGE_SIZE=64, but got {resolved_image_size}."
        )

    dataset = CelebAAlignedDataset(
        data_root=resolved_data_root,
        transform=build_celeba_transform(),
        max_images=max_images,
    )

    return DataLoader(
        dataset,
        batch_size=resolved_batch_size,
        shuffle=shuffle,
        num_workers=resolved_num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )


def save_real_samples_grid(
    batch: Tensor,
    output_path: Optional[str] = None,
    nrow: int = 8,
) -> Path:
    """Save a denormalized real image grid to disk."""
    target_path = Path(output_path) if output_path is not None else Path(config.RESULTS_DIR) / "data" / "real_samples_grid.png"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    save_image(denormalize_to_01(batch), target_path, nrow=nrow)
    return target_path


def run_sanity_check(
    data_root: Optional[str] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    max_images: Optional[int] = None,
) -> dict:
    """Run dataset sanity checks and save a real sample grid."""
    loader = create_dataloader(
        data_root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
        max_images=max_images,
    )

    batch = next(iter(loader))
    expected_batch = batch_size if batch_size is not None else config.BATCH_SIZE

    if batch.shape != (expected_batch, 3, 64, 64):
        raise AssertionError(
            f"Unexpected batch shape: {tuple(batch.shape)} != ({expected_batch}, 3, 64, 64)"
        )

    batch_min = float(batch.min().item())
    batch_max = float(batch.max().item())

    if batch_min < -1.05:
        raise AssertionError(f"batch.min() too low: {batch_min} < -1.05")
    if batch_max > 1.05:
        raise AssertionError(f"batch.max() too high: {batch_max} > 1.05")

    grid_path = save_real_samples_grid(batch)
    if not grid_path.exists():
        raise AssertionError(f"Grid image was not created: {grid_path}")

    return {
        "batch_shape": tuple(batch.shape),
        "batch_min": batch_min,
        "batch_max": batch_max,
        "grid_path": str(grid_path),
        "num_images": len(loader.dataset),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CelebA 64x64 dataset sanity checker")
    parser.add_argument("--data_root", type=str, default=config.DATA_ROOT)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--max_images", type=int, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    stats = run_sanity_check(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_images=args.max_images,
    )
    print("Dataset sanity check passed.")
    print(f"- dataset images used: {stats['num_images']}")
    print(f"- batch shape: {stats['batch_shape']}")
    print(f"- batch min: {stats['batch_min']:.4f}")
    print(f"- batch max: {stats['batch_max']:.4f}")
    print(f"- grid saved: {stats['grid_path']}")


if __name__ == "__main__":
    main()
