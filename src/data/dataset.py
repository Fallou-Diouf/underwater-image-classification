from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Statistiques officielles ImageNet-1K
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CLASS_TO_IDX = {
    "fish_01": 0,
    "fish_02": 1,
    "fish_03": 2,
    "fish_04": 3,
    "fish_05": 4,
}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


def get_base_transform(split: str, image_size: int = 224) -> transforms.Compose:
    """
    Transformations géométriques et conversion en tenseur [0, 1].
    Séparée de la normalisation ImageNet pour permettre l'injection
    de dégradations physiques dans [0, 1] sur le jeu de test (Phase 5).
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),  # Convertit PIL [0, 255] -> Tensor float32 [0.0, 1.0]
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])


def get_imagenet_normalizer() -> transforms.Normalize:
    """Normalisation standard attendue par ResNet18 pré-entraîné sur ImageNet."""
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


class FishDataset(Dataset):
    """Dataset PyTorch pour Fish4Knowledge (5 classes équilibrées)."""

    def __init__(
        self,
        splits_csv: Path | str,
        split: str,
        image_size: int = 224,
        degradation_fn=None,
        normalize: bool = True,
    ):
        df = pd.read_csv(splits_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.split = split
        self.base_transform = get_base_transform(split=split, image_size=image_size)
        self.degradation_fn = degradation_fn
        self.normalizer = get_imagenet_normalizer() if normalize else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        label = CLASS_TO_IDX[row["class_id"]]

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            # 1. Redimensionnement 224x224 et passage dans [0.0, 1.0] (C, H, W)
            tensor_01 = self.base_transform(img)

        # 2. Application éventuelle d'une dégradation physique dans [0.0, 1.0] (Phase 5)
        if self.degradation_fn is not None:
            tensor_01 = self.degradation_fn(tensor_01)

        # 3. Normalisation ImageNet avant passage dans ResNet18
        if self.normalizer is not None:
            tensor_out = self.normalizer(tensor_01)
        else:
            tensor_out = tensor_01

        return tensor_out, label