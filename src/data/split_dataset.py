from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

MANIFEST_PATH = Path("data/dataset_manifest.csv")
SPLITS_PATH = Path("data/dataset_splits.csv")
TABLES_DIR = Path("results/tables")
RANDOM_SEED = 42


def create_stratified_group_splits(manifest_path: Path, seed: int = 42) -> pd.DataFrame:
    """
    Divise le dataset de 1500 images en Train (~70%), Val (~15%), Test (~15%)
    en garantissant qu'aucun track_id n'est partagé entre les splits (zéro data leakage).
    """
    df = pd.read_csv(manifest_path)

    # Diagnostic initial des track_ids dans les 1500 images sélectionnées
    total_unique_tracks = df["track_id"].nunique()
    repeated_tracks = df["track_id"].value_counts()
    n_repeated = (repeated_tracks > 1).sum()
    print(f"[DIAGNOSTIC] Sur {len(df)} images : {total_unique_tracks} track_ids uniques "
          f"({n_repeated} track_ids apparaissent plusieurs fois).")

    # Étape 1 : Séparer 70% Train vs 30% Temp (Val + Test)
    # Avec n_splits=10, 7 folds = 70%, 3 folds = 30%
    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds_outer = list(sgkf_outer.split(df, y=df["class_id"], groups=df["track_id"]))

    # On prend les 3 premiers folds pour Temp (30%), les 7 restants pour Train (70%)
    temp_idx = []
    for fold_id in [0, 1, 2]:
        _, val_idx = folds_outer[fold_id]
        temp_idx.extend(val_idx)

    df["split"] = "train"
    df.loc[temp_idx, "split"] = "temp"

    # Étape 2 : Séparer Temp (30%) en deux moitiés égales : Val (15%) et Test (15%)
    temp_df = df[df["split"] == "temp"].copy()
    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    val_rel_idx, test_rel_idx = next(
        sgkf_inner.split(temp_df, y=temp_df["class_id"], groups=temp_df["track_id"])
    )

    val_indices = temp_df.iloc[val_rel_idx].index
    test_indices = temp_df.iloc[test_rel_idx].index

    df.loc[val_indices, "split"] = "val"
    df.loc[test_indices, "split"] = "test"

    # Vérification stricte de l'absence de fuite de données (Data Leakage)
    train_tracks = set(df[df["split"] == "train"]["track_id"])
    val_tracks = set(df[df["split"] == "val"]["track_id"])
    test_tracks = set(df[df["split"] == "test"]["track_id"])

    assert len(train_tracks & val_tracks) == 0, "FUITE DÉTECTÉE entre Train et Val !"
    assert len(train_tracks & test_tracks) == 0, "FUITE DÉTECTÉE entre Train et Test !"
    assert len(val_tracks & test_tracks) == 0, "FUITE DÉTECTÉE entre Val et Test !"
    print("[SÉCURITÉ] Vérification anti-leakage réussie : 0 track_id partagé entre Train, Val et Test.")

    return df


def summarize_splits(df: pd.DataFrame, tables_dir: Path) -> None:
    """Affiche et sauvegarde la répartition exacte par classe et par split."""
    summary = pd.crosstab(df["class_id"], df["split"], margins=True, margins_name="Total")
    summary = summary[["train", "val", "test", "Total"]]
    summary.to_csv(tables_dir / "02_dataset_splits_summary.csv")

    print("\n--- RÉPARTITION DES IMAGES PAR CLASSE ET PAR SPLIT ---")
    print(summary.to_string())


if __name__ == "__main__":
    df_splits = create_stratified_group_splits(MANIFEST_PATH, seed=RANDOM_SEED)
    summarize_splits(df_splits, TABLES_DIR)
    df_splits.to_csv(SPLITS_PATH, index=False)
    print(f"\n[INFO] Fichier de splits sauvegardé : {SPLITS_PATH}")