import os
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

# Configuration des chemins et de la graine aléatoire
RAW_DIR = Path("data/raw")
EXTRACTED_DIR = Path("data/extracted")
FIGURES_DIR = Path("results/figures")
TABLES_DIR = Path("results/tables")
MANIFEST_PATH = Path("data/dataset_manifest.csv")

CLASSES = ["fish_01", "fish_02", "fish_03", "fish_04", "fish_05"]
SAMPLES_PER_CLASS = 300
RANDOM_SEED = 42
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def extract_archives(raw_dir: Path, extracted_dir: Path, classes: list[str]) -> None:
    """Extrait les archives .tar dans des sous-dossiers propres par classe."""
    for cls in classes:
        tar_path = raw_dir / f"{cls}.tar"
        target_dir = extracted_dir / cls
        target_dir.mkdir(parents=True, exist_ok=True)

        if not tar_path.exists():
            raise FileNotFoundError(f"Archive introuvable : {tar_path}")

        # Évite de ré-extraire si déjà fait
        existing_files = list(target_dir.glob("*"))
        if len(existing_files) > 0:
            print(f"[INFO] {cls} déjà extrait ({len(existing_files)} fichiers).")
            continue

        print(f"[INFO] Extraction de {tar_path.name}...")
        with tarfile.open(tar_path, "r") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    filename = Path(member.name).name
                    # Ignorer les fichiers cachés système et vérifier l'extension
                    if not filename.startswith(".") and Path(filename).suffix.lower() in VALID_EXTENSIONS:
                        member.name = filename  # Aplatir l'arborescence
                        tar.extract(member, path=target_dir)


def audit_images(extracted_dir: Path, classes: list[str]) -> pd.DataFrame:
    """Vérifie l'intégrité de chaque image et collecte ses métadonnées."""
    records = []
    corrupted_count = 0

    for cls in classes:
        cls_dir = extracted_dir / cls
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:
                # 1. Vérification structurelle du fichier
                with Image.open(img_path) as img:
                    img.verify()

                # 2. Réouverture pour lire les dimensions et le mode couleur
                with Image.open(img_path) as img:
                    width, height = img.size
                    mode = img.mode

                if mode != "RGB":
                    corrupted_count += 1
                    continue

                # Extraction d'un éventuel identifiant de trajectoire (ex: fish_00001234_0001.png)
                stem_parts = img_path.stem.rsplit("_", 1)
                track_id = stem_parts[0] if len(stem_parts) == 2 else img_path.stem

                records.append({
                    "class_id": cls,
                    "filename": img_path.name,
                    "filepath": str(img_path),
                    "track_id": track_id,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 3),
                    "area": width * height
                })

            except Exception as e:
                corrupted_count += 1
                print(f"[WARN] Image corrompue ignorée ({img_path.name}) : {e}")

    print(f"\n[AUDIT] Total images valides : {len(records)} | Corrompues/non-RGB : {corrupted_count}")
    return pd.DataFrame(records)


def compute_statistics(df: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Calcule et sauvegarde les statistiques descriptives par classe."""
    stats = df.groupby("class_id").agg(
        total_images=("filename", "count"),
        unique_tracks=("track_id", "nunique"),
        mean_width=("width", "mean"),
        std_width=("width", "std"),
        min_width=("width", "min"),
        max_width=("width", "max"),
        mean_height=("height", "mean"),
        std_height=("height", "std"),
        min_height=("height", "min"),
        max_height=("height", "max"),
        mean_aspect_ratio=("aspect_ratio", "mean")
    ).round(2)

    stats.to_csv(tables_dir / "01_dataset_raw_stats.csv")
    print("\n--- STATISTIQUES DU DATASET BRUT (TOP 5 CLASSES) ---")
    print(stats.to_string())
    return stats


def plot_sample_grid(df: pd.DataFrame, classes: list[str], figures_dir: Path, n_samples: int = 6) -> None:
    """Génère une grille visuelle d'exemples bruts par classe."""
    fig, axes = plt.subplots(len(classes), n_samples, figsize=(15, 11))
    fig.suptitle("Exemples bruts du dataset Fish4Knowledge (résolutions natives)", fontsize=14, fontweight="bold", y=0.98)

    for row_idx, cls in enumerate(classes):
        cls_df = df[df["class_id"] == cls].sample(n=n_samples, random_state=RANDOM_SEED)
        for col_idx, (_, row) in enumerate(cls_df.iterrows()):
            ax = axes[row_idx, col_idx]
            with Image.open(row["filepath"]) as img:
                ax.imshow(img)
            ax.set_title(f"{row['width']}x{row['height']}px", fontsize=9)
            ax.axis("off")
            if col_idx == 0:
                ax.text(-0.15, 0.5, cls, transform=ax.transAxes, fontsize=11,
                        fontweight="bold", va="center", ha="right", rotation=90)

    plt.tight_layout()
    out_path = figures_dir / "01_raw_samples_grid.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Figure sauvegardée : {out_path}")


def create_balanced_manifest(df: pd.DataFrame, samples_per_class: int, seed: int, manifest_path: Path) -> pd.DataFrame:
    """Sélectionne aléatoirement 300 images par classe et sauvegarde le manifeste."""
    sampled_dfs = []
    for cls, group in df.groupby("class_id"):
        if len(group) < samples_per_class:
            raise ValueError(f"La classe {cls} n'a que {len(group)} images (< {samples_per_class}).")
        sampled = group.sample(n=samples_per_class, random_state=seed)
        sampled_dfs.append(sampled)

    balanced_df = pd.concat(sampled_dfs, ignore_index=True)
    balanced_df.to_csv(manifest_path, index=False)
    print(f"[INFO] Manifeste équilibré sauvegardé ({len(balanced_df)} images) : {manifest_path}")
    return balanced_df


if __name__ == "__main__":
    extract_archives(RAW_DIR, EXTRACTED_DIR, CLASSES)
    df_all = audit_images(EXTRACTED_DIR, CLASSES)
    compute_statistics(df_all, TABLES_DIR)
    plot_sample_grid(df_all, CLASSES, FIGURES_DIR, n_samples=6)
    df_balanced = create_balanced_manifest(df_all, SAMPLES_PER_CLASS, RANDOM_SEED, MANIFEST_PATH)

    print("\n--- APERÇU DES NOMS DE FICHIERS ET TRACK_IDS ---")
    print(df_balanced[["class_id", "filename", "track_id"]].head(10).to_string(index=False))