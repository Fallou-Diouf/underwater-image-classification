from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from src.data.dataset import FishDataset, IDX_TO_CLASS, CLASS_TO_IDX
from src.models.train_baseline import build_resnet18, get_device

SPLITS_CSV = Path("data/dataset_splits.csv")
CHECKPOINT_PATH = Path("models/resnet18_baseline_best.pth")
FIGURES_DIR = Path("results/figures")
TABLES_DIR = Path("results/tables")
CLASS_NAMES = [IDX_TO_CLASS[i] for i in range(len(IDX_TO_CLASS))]


@torch.no_grad()
def run_inference(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Exécute l'inférence sur un DataLoader et retourne prédictions, labels et probabilités."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    for inputs, labels in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    return {
        "y_true": np.array(all_labels),
        "y_pred": np.array(all_preds),
        "y_prob": np.array(all_probs),
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> np.ndarray:
    """Calcule, sauvegarde en CSV et trace la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(TABLES_DIR / "04_baseline_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Matrice de confusion — ResNet18 Baseline (Test Set, N=225)", fontweight="bold", pad=12)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_baseline_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()
    return cm


def plot_sample_predictions(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
) -> None:
    """Affiche les erreurs éventuelles ainsi que des prédictions correctes représentatives."""
    errors_idx = np.where(y_true != y_pred)[0]
    correct_idx = np.where(y_true == y_pred)[0]

    # Sélectionner jusqu'à 5 erreurs + suffisamment de prédictions correctes pour faire 10 vignettes (2x5)
    selected_errors = list(errors_idx[:5])
    rng = np.random.default_rng(42)
    n_correct_needed = 10 - len(selected_errors)
    selected_correct = list(rng.choice(correct_idx, size=n_correct_needed, replace=False))
    selected_indices = selected_errors + selected_correct

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
    fig.suptitle(
        f"Exemples de prédictions sur le Test Set ({len(errors_idx)} erreur(s) au total sur {len(y_true)} images)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    for ax, idx in zip(axes.flat, selected_indices):
        row = test_df.iloc[idx]
        true_cls = IDX_TO_CLASS[y_true[idx]]
        pred_cls = IDX_TO_CLASS[y_pred[idx]]
        conf = y_prob[idx, y_pred[idx]] * 100
        is_correct = y_true[idx] == y_pred[idx]

        with Image.open(row["filepath"]) as img:
            ax.imshow(img.resize((224, 224)))

        color = "darkgreen" if is_correct else "crimson"
        status = "OK" if is_correct else "ERREUR"
        ax.set_title(f"[{status}] Réel: {true_cls}\nPrédit: {pred_cls} ({conf:.1f}%)", fontsize=9, color=color, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    device = get_device()
    test_dataset = FishDataset(SPLITS_CSV, split="test")
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Chargement du meilleur checkpoint
    model = build_resnet18(num_classes=len(CLASS_NAMES)).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[INFO] Modèle chargé depuis {CHECKPOINT_PATH} (époque {checkpoint['epoch']}).")

    # Inférence
    results = run_inference(model, test_loader, device)
    y_true, y_pred, y_prob = results["y_true"], results["y_pred"], results["y_prob"]

    # Calcul des métriques
    test_acc = accuracy_score(y_true, y_pred)
    mean_conf = np.max(y_prob, axis=1).mean()
    report_str = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    report_dict = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    pd.DataFrame(report_dict).transpose().to_csv(TABLES_DIR / "04_baseline_classification_report.csv")

    print(f"\n==========================================")
    print(f" TEST ACCURACY BASELINE : {test_acc * 100:.2f}% ({np.sum(y_true == y_pred)}/{len(y_true)})")
    print(f" CONFIANCE SOFTMAX MOYENNE : {mean_conf * 100:.2f}%")
    print(f"==========================================\n")
    print("--- RAPPORT DE CLASSIFICATION PAR CLASSE ---")
    print(report_str)

    cm = save_confusion_matrix(y_true, y_pred, CLASS_NAMES)
    print("--- MATRICE DE CONFUSION (EFFECTIFS) ---")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())

    plot_sample_predictions(
        test_dataset.df, y_true, y_pred, y_prob, FIGURES_DIR / "04_baseline_predictions_grid.png"
    )
    print(f"\n[INFO] Figures sauvegardées dans {FIGURES_DIR}/")


if __name__ == "__main__":
    main()