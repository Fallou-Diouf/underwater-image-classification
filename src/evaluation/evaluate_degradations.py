from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.data.dataset import FishDataset, IDX_TO_CLASS
from src.models.train_baseline import build_resnet18, get_device
from src.evaluation.evaluate_baseline import run_inference
from src.degradations.underwater import DEGRADATION_CONFIGS, get_degradation_callable

SPLITS_CSV = Path("data/dataset_splits.csv")
CHECKPOINT_PATH = Path("models/resnet18_baseline_best.pth")
FIGURES_DIR = Path("results/figures")
TABLES_DIR = Path("results/tables")
CLASS_NAMES = [IDX_TO_CLASS[i] for i in range(len(IDX_TO_CLASS))]
SEED = 42


def plot_degradation_visual_grid(sample_idx: int = 0) -> None:
    """
    Génère une grille 4x6 montrant l'effet visuel progressif des 4 dégradations
    sur les 5 niveaux de sévérité à partir d'une image de test de référence.
    """
    clean_dataset = FishDataset(SPLITS_CSV, split="test", degradation_fn=None, normalize=False)
    clean_tensor, label_idx = clean_dataset[sample_idx]
    clean_img_np = clean_tensor.numpy().transpose(1, 2, 0)
    true_class = IDX_TO_CLASS[label_idx]

    deg_keys = list(DEGRADATION_CONFIGS.keys())
    fig, axes = plt.subplots(len(deg_keys), 6, figsize=(16, 10.5))
    fig.suptitle(
        f"Visualisation des 4 dégradations sous-marines sur 5 niveaux de sévérité (Test sample #{sample_idx} — {true_class})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    for row_idx, deg_key in enumerate(deg_keys):
        cfg = DEGRADATION_CONFIGS[deg_key]
        disp_name = cfg["display_name"]
        param_name = cfg["param_name"]
        levels = cfg["levels"]

        # Colonne 0 : Image originale (224x224)
        ax0 = axes[row_idx, 0]
        ax0.imshow(clean_img_np)
        ax0.set_title("Original (Baseline)", fontsize=9, fontweight="bold")
        ax0.axis("off")
        ax0.text(
            -0.12, 0.5, disp_name, transform=ax0.transAxes,
            fontsize=10.5, fontweight="bold", va="center", ha="right", rotation=90
        )

        # Colonnes 1 à 5 : Niveaux de sévérité croissants
        for col_idx, lvl in enumerate(levels, start=1):
            deg_fn = get_degradation_callable(deg_key, level=lvl, seed=SEED)
            deg_tensor = deg_fn(clean_tensor)
            deg_np = deg_tensor.numpy().transpose(1, 2, 0)

            ax = axes[row_idx, col_idx]
            ax.imshow(deg_np)
            ax.set_title(f"Niv. {col_idx} ({param_name}={lvl})", fontsize=9)
            ax.axis("off")

    plt.tight_layout()
    out_path = FIGURES_DIR / "06_degradations_examples.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Planche visuelle des dégradations sauvegardée : {out_path}")


def plot_robustness_curves(results_df: pd.DataFrame, baseline_acc: float, baseline_f1: float) -> None:
    """Trace l'évolution de l'Accuracy et du F1-score selon le niveau de sévérité (1 à 5)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    markers = {"color_attenuation": "o", "haze": "s", "blur": "^", "noise": "D"}
    colors = {"color_attenuation": "#1f77b4", "haze": "#2ca02c", "blur": "#ff7f0e", "noise": "#d62728"}

    # Panneau 1 : Accuracy (%)
    axes[0].axhline(
        baseline_acc * 100, color="black", linestyle="--", linewidth=1.3,
        label=f"Baseline ({baseline_acc*100:.2f}%)"
    )
    for deg_key, cfg in DEGRADATION_CONFIGS.items():
        sub = results_df[results_df["degradation"] == deg_key].sort_values("severity_rank")
        axes[0].plot(
            sub["severity_rank"], sub["accuracy"] * 100,
            marker=markers[deg_key], color=colors[deg_key], linewidth=2, markersize=6,
            label=cfg["display_name"]
        )
    axes[0].set_title("Impact de la sévérité sur la Test Accuracy", fontweight="bold")
    axes[0].set_xlabel("Niveau de sévérité (1 = faible, 5 = extrême)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylim(15, 103)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower left")

    # Panneau 2 : Macro F1-score (%)
    axes[1].axhline(
        baseline_f1 * 100, color="black", linestyle="--", linewidth=1.3,
        label=f"Baseline ({baseline_f1*100:.2f}%)"
    )
    for deg_key, cfg in DEGRADATION_CONFIGS.items():
        sub = results_df[results_df["degradation"] == deg_key].sort_values("severity_rank")
        axes[1].plot(
            sub["severity_rank"], sub["macro_f1"] * 100,
            marker=markers[deg_key], color=colors[deg_key], linewidth=2, markersize=6,
            label=cfg["display_name"]
        )
    axes[1].set_title("Impact de la sévérité sur le Macro F1-score", fontweight="bold")
    axes[1].set_xlabel("Niveau de sévérité (1 = faible, 5 = extrême)")
    axes[1].set_ylabel("Macro F1-score (%)")
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].set_ylim(15, 103)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    out_path = FIGURES_DIR / "06_robustness_curves.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Courbes de robustesse sauvegardées : {out_path}")


def plot_severe_confusion_matrices(severe_cms: dict) -> None:
    """Affiche les 4 matrices de confusion au niveau de sévérité maximal (Niveau 5)."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    fig.suptitle(
        "Matrices de confusion au niveau de sévérité maximal (Niveau 5)",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )

    for ax, (deg_key, info) in zip(axes, severe_cms.items()):
        disp = ConfusionMatrixDisplay(confusion_matrix=info["cm"], display_labels=CLASS_NAMES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{info['title']}\nAcc: {info['acc']*100:.2f}%", fontsize=10, fontweight="bold")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel" if ax == axes[0] else "")
        ax.tick_params(axis="x", rotation=35)

    plt.tight_layout()
    out_path = FIGURES_DIR / "06_confusion_matrices_severe.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Matrices de confusion sévères sauvegardées : {out_path}")


def main() -> None:
    device = get_device()

    # 1. Charger le modèle baseline déjà entraîné (sans réentraînement)
    model = build_resnet18(num_classes=len(CLASS_NAMES)).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[INFO] Modèle baseline chargé (époque {checkpoint['epoch']}) sur {device}.")

    # 2. Référence baseline propre sur le jeu de test
    clean_test_dataset = FishDataset(SPLITS_CSV, split="test", degradation_fn=None)
    clean_loader = DataLoader(clean_test_dataset, batch_size=32, shuffle=False)
    base_res = run_inference(model, clean_loader, device)
    base_acc = accuracy_score(base_res["y_true"], base_res["y_pred"])
    _, _, base_f1, _ = precision_recall_fscore_support(
        base_res["y_true"], base_res["y_pred"], average="macro", zero_division=0
    )

    # 3. Générer la planche visuelle des 4 dégradations sur 5 niveaux
    # On choisit l'index 10 (ou 0) pour une visualisation claire d'un poisson coloré
    plot_degradation_visual_grid(sample_idx=10)

    # 4. Évaluer les 4 x 5 = 20 configurations expérimentales
    summary_records = []
    per_class_records = []
    severe_cms = {}

    print("\n--- ÉVALUATION DES 20 CONFIGURATIONS DE DÉGRADATION ---")
    for deg_key, cfg in DEGRADATION_CONFIGS.items():
        disp_name = cfg["display_name"]
        param_name = cfg["param_name"]
        levels = cfg["levels"]

        for rank, lvl in enumerate(levels, start=1):
            deg_fn = get_degradation_callable(deg_key, level=lvl, seed=SEED)
            deg_dataset = FishDataset(SPLITS_CSV, split="test", degradation_fn=deg_fn)
            deg_loader = DataLoader(deg_dataset, batch_size=32, shuffle=False)

            res = run_inference(model, deg_loader, device)
            y_true, y_pred, y_prob = res["y_true"], res["y_pred"], res["y_prob"]

            # Vérification de l'invariance des labels de référence
            assert np.array_equal(y_true, base_res["y_true"]), "Les labels de test ont changé !"

            acc = accuracy_score(y_true, y_pred)
            prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )
            _, rec_per_class, f1_per_class, _ = precision_recall_fscore_support(
                y_true, y_pred, average=None, zero_division=0
            )
            mean_conf = float(np.max(y_prob, axis=1).mean())

            abs_drop_pp = (base_acc - acc) * 100.0
            rel_drop_pct = ((base_acc - acc) / base_acc) * 100.0

            summary_records.append({
                "degradation": deg_key,
                "display_name": disp_name,
                "severity_rank": rank,
                "param_name": param_name,
                "param_value": lvl,
                "accuracy": round(acc, 4),
                "accuracy_pct": round(acc * 100, 2),
                "abs_drop_pp": round(abs_drop_pp, 2),
                "rel_drop_pct": round(rel_drop_pct, 2),
                "macro_precision": round(prec_macro, 4),
                "macro_recall": round(rec_macro, 4),
                "macro_f1": round(f1_macro, 4),
                "mean_confidence": round(mean_conf, 4),
            })

            class_row = {
                "degradation": deg_key,
                "severity_rank": rank,
                "param_value": lvl,
            }
            for c_idx, c_name in enumerate(CLASS_NAMES):
                class_row[f"{c_name}_recall"] = round(float(rec_per_class[c_idx]), 4)
                class_row[f"{c_name}_f1"] = round(float(f1_per_class[c_idx]), 4)
            per_class_records.append(class_row)

            # Conserver la matrice de confusion au niveau maximal (rank == 5)
            if rank == 5:
                severe_cms[deg_key] = {
                    "title": f"{disp_name} ({param_name}={lvl})",
                    "acc": acc,
                    "cm": confusion_matrix(y_true, y_pred),
                }

            print(
                f"{disp_name:<18} | Niv {rank} ({param_name}={lvl:<4}) | "
                f"Acc: {acc*100:6.2f}% | Chute abs: {abs_drop_pp:+6.2f} pp | "
                f"Chute rel: {rel_drop_pct:6.2f}% | F1: {f1_macro*100:6.2f}% | Conf: {mean_conf*100:5.2f}%"
            )

    # 5. Sauvegarde des tableaux et graphiques
    results_df = pd.DataFrame(summary_records)
    results_df.to_csv(TABLES_DIR / "06_robustness_results_20_configs.csv", index=False)

    per_class_df = pd.DataFrame(per_class_records)
    per_class_df.to_csv(TABLES_DIR / "06_per_class_recall_20_configs.csv", index=False)

    plot_robustness_curves(results_df, baseline_acc=base_acc, baseline_f1=base_f1)
    plot_severe_confusion_matrices(severe_cms)
    print(f"\n[TERMINÉ] Tous les tableaux et figures de la Phase 6 ont été générés.")


if __name__ == "__main__":
    main()
