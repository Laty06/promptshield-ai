"""
PromptShield AI - Chargement du jeu de données d'entraînement.

Un seul endroit à modifier si on change de jeu de données.
Jeu actuel : Shomi28/prompt-injection-dataset (colonnes : text, label ; 0 = sûr, 1 = injection).
"""

from datasets import load_dataset

DATASET_NAME = "Shomi28/prompt-injection-dataset"
TEXT_COL = "text"
LABEL_COL = "label"


def load_data():
    """
    Retourne un dictionnaire {"train": (textes, labels), "validation": (...), "test": (...)}.
    La clé "validation" n'existe que si le jeu de données la fournit.
    """
    ds = load_dataset(DATASET_NAME)
    out = {}
    for split in ["train", "validation", "test"]:
        if split in ds:
            out[split] = (list(ds[split][TEXT_COL]), list(ds[split][LABEL_COL]))
    if "train" not in out or "test" not in out:
        raise ValueError(f"Le jeu {DATASET_NAME} doit avoir au moins 'train' et 'test'.")
    return out


def normalize(text):
    return " ".join(str(text).lower().split())


def overlap(texts_a, texts_b):
    """Textes (normalisés) présents à la fois dans a et dans b : signe de data leakage."""
    return sorted({normalize(t) for t in texts_a} & {normalize(t) for t in texts_b})
