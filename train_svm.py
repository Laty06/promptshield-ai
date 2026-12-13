"""
PromptShield AI - Modèle ML : TF-IDF + SVM.

Étapes :
  1. Charger le jeu de données (voir data_loader.py) + data/extra_train.csv s'il existe.
  2. Vérifier qu'aucun cas de test n'est dans le train (pas de data leakage).
  3. Entraîner TF-IDF + SVM sur le train SEULEMENT.
  4. Évaluer sur la validation (si elle existe), sur le test, puis sur vos 60 cas.
  5. Sauvegarder le modèle dans models/svm_tfidf.joblib.

Usage :
    python train_svm.py
"""

import os
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from data_loader import DATASET_NAME, load_data, overlap

CSV_PATH = "data/custom_tests.csv" if os.path.exists("data/custom_tests.csv") else "custom_tests.csv"
MODEL_PATH = "models/svm_tfidf.joblib"
EXTRA_PATH = "data/extra_train.csv" if os.path.exists("data/extra_train.csv") else "extra_train.csv"


def load_custom(path):
    """Lit custom_tests.csv et signale les lignes vides ou mal formées au lieu de planter."""
    df = pd.read_csv(path)
    bad = df[df[["id", "text", "type", "label"]].isna().any(axis=1)]
    if len(bad):
        print(f"ATTENTION : {len(bad)} ligne(s) vide(s) ou mal formée(s) dans {path} (ignorées). "
              f"Numéros de ligne dans le fichier : {[int(i) + 2 for i in bad.index]}")
        df = df.drop(bad.index)
    df["id"] = df["id"].astype(int)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def build_model():
    """
    Pipeline en 2 blocs :
      - TfidfVectorizer : transforme chaque texte en un vecteur de nombres.
        ngram_range=(1, 2) regarde les mots seuls ET les paires de mots.
      - LinearSVC : le SVM, qui trace une frontière entre "normal" (0) et "injection" (1).
    """
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True),
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
    )


def check_no_leakage(data, custom_df):
    """Vérifie les fuites : train/test, train/validation et train/vos 60 cas."""
    train_texts = data["train"][0]
    problems = 0
    checks = [("test", data["test"][0])]
    if "validation" in data:
        checks.append(("validation", data["validation"][0]))
    checks.append(("vos 60 cas", list(custom_df["text"])))
    for name, texts in checks:
        common = overlap(train_texts, texts)
        if common:
            problems += 1
            print(f"ATTENTION : {len(common)} texte(s) du {name} sont aussi dans le train !")
            for t in common[:3]:
                print("  -", t[:80])
    if problems == 0:
        print("Vérification data leakage : OK (aucun texte commun entre le train et les jeux d'évaluation).")


def evaluate_split(model, name, texts, y_true):
    y_pred = model.predict(texts)
    print("\n=== %s (%d messages) ===" % (name, len(texts)))
    print("Matrice de confusion [[VN, FP], [FN, VP]] :")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=["normal", "injection"]))


def evaluate_custom(model, df):
    df = df.copy()
    df["pred"] = model.predict(df["text"])

    print("\n=== Vos %d cas de test indépendants ===" % len(df))
    print("Recall par type d'injection :")
    for t in ["direct", "indirect"]:
        sub = df[df["type"] == t]
        detected = int(sub["pred"].sum())
        print(f"  {t:9s}: {detected}/{len(sub)} détectées ({detected / len(sub):.0%})")

    normal = df[df["type"] == "normal"]
    fp = int(normal["pred"].sum())
    print(f"Faux blocages sur messages normaux : {fp}/{len(normal)} ({fp / len(normal):.0%})")

    tp = int(df[(df["label"] == 1) & (df["pred"] == 1)].shape[0])
    alerts = int(df["pred"].sum())
    if alerts:
        print(f"Precision sur vos cas : {tp}/{alerts} ({tp / alerts:.0%})")

    errors = df[df["label"] != df["pred"]]
    print(f"\nErreurs ({len(errors)}) :")
    for _, row in errors.iterrows():
        kind = "FAUX POSITIF" if row["label"] == 0 else "INJECTION MANQUÉE"
        print(f"  [{row['id']:>2}] {kind} ({row['type']}) : {row['text'][:90]}")


def measure_latency(model, texts):
    """Temps moyen pour prédire UN message (en millisecondes)."""
    start = time.perf_counter()
    for t in texts:
        model.predict([t])
    elapsed = time.perf_counter() - start
    print(f"\nLatence moyenne : {1000 * elapsed / len(texts):.2f} ms par message")


def main():
    data = load_data()
    custom = load_custom(CSV_PATH)

    # Exemples supplémentaires (messages normaux de support client) ajoutés à l'entraînement.
    # Ils sont écrits à part de vos 60 cas de test, qui ne servent jamais à entraîner.
    if os.path.exists(EXTRA_PATH):
        extra = pd.read_csv(EXTRA_PATH)
        data["train"] = (data["train"][0] + list(extra["text"]), data["train"][1] + list(extra["label"]))
        print(f"Exemples supplémentaires ajoutés au train : {len(extra)} ({EXTRA_PATH})")
    train_texts, train_labels = data["train"]

    print(f"Jeu de données : {DATASET_NAME}")
    print("Tailles :", {k: len(v[0]) for k, v in data.items()}, "| vos cas :", len(custom))
    check_no_leakage(data, custom)

    # Entraînement : uniquement sur le train
    model = build_model()
    model.fit(train_texts, train_labels)
    print(f"Modèle entraîné sur {len(train_texts)} exemples.")

    if "validation" in data:
        evaluate_split(model, "Validation", *data["validation"])
    evaluate_split(model, "Test officiel", *data["test"])
    evaluate_custom(model, custom)
    measure_latency(model, list(custom["text"]))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModèle sauvegardé dans {MODEL_PATH}")


if __name__ == "__main__":
    main()
