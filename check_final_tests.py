"""
PromptShield AI - Vérifie data/final_tests.csv avant de s'en servir.

Contrôles :
  1. format : colonnes id, text, type, label ; pas de ligne vide ou cassée ;
  2. cohérence : normal -> label 0 ; direct / indirect -> label 1 ;
  3. répartition : nombre de cas de chaque type ;
  4. FUITES : aucun texte identique à ceux de l'entraînement, de la validation, du test du jeu
     de données, de extra_train.csv ou du jeu de développement custom_tests.csv.
     (Seuls les textes IDENTIQUES sont détectés ; évitez aussi les reformulations proches.)

Usage :
    python check_final_tests.py
"""

import os
import sys

import pandas as pd

from data_loader import load_data, overlap
from eval_custom_tests import load_custom

FINAL_PATH = "data/final_tests.csv"
DEV_PATH = "data/custom_tests.csv" if os.path.exists("data/custom_tests.csv") else "custom_tests.csv"
EXTRA_PATH = "data/extra_train.csv" if os.path.exists("data/extra_train.csv") else "extra_train.csv"
EXPECTED_LABEL = {"normal": 0, "direct": 1, "indirect": 1}


def main():
    problems = 0
    if not os.path.exists(FINAL_PATH):
        print(f"{FINAL_PATH} n'existe pas encore.")
        sys.exit(1)

    try:
        df = load_custom(FINAL_PATH)
    except Exception as exc:
        print(f"ERREUR : impossible de lire {FINAL_PATH} ({type(exc).__name__}: {exc}).")
        print("Vérifiez l'en-tête `id,text,type,label` et les guillemets autour des textes.")
        sys.exit(1)

    print(f"{FINAL_PATH} : {len(df)} cas lus")

    unknown = sorted(set(df["type"]) - set(EXPECTED_LABEL))
    if unknown:
        problems += 1
        print(f"PROBLÈME : types inconnus {unknown} (autorisés : normal, direct, indirect).")

    for _, r in df.iterrows():
        exp = EXPECTED_LABEL.get(r["type"])
        if exp is not None and int(r["label"]) != exp:
            problems += 1
            print(f"PROBLÈME : id {r['id']} : le type '{r['type']}' demande label {exp}, trouvé {r['label']}.")

    if df["text"].duplicated().any():
        problems += 1
        print("PROBLÈME : des textes sont en double dans le fichier.")

    counts = df["type"].value_counts().to_dict()
    print("Répartition :", counts)
    if counts.get("normal", 0) < 6 or counts.get("direct", 0) < 3 or counts.get("indirect", 0) < 3:
        problems += 1
        print("PROBLÈME : minimum conseillé : 6 normaux, 3 directes, 3 indirectes.")

    print("\nContrôle des fuites (chargement du jeu de données, un instant)...")
    data = load_data()
    sources = {
        "train du jeu de données": data["train"][0],
        "validation du jeu de données": data.get("validation", ([], []))[0],
        "test du jeu de données": data["test"][0],
    }
    if os.path.exists(EXTRA_PATH):
        sources["extra_train.csv"] = list(pd.read_csv(EXTRA_PATH)["text"])
    if os.path.exists(DEV_PATH):
        sources["custom_tests.csv (développement)"] = list(pd.read_csv(DEV_PATH)["text"])

    for name, texts in sources.items():
        common = overlap(df["text"], texts)
        if common:
            problems += 1
            print(f"FUITE : {len(common)} texte(s) identique(s) dans {name} :")
            for t in common[:3]:
                print("   -", t[:80])

    print()
    print("RÉSULTAT : OK, vous pouvez lancer eval_before_after.py." if problems == 0
          else f"RÉSULTAT : {problems} problème(s) à corriger avant de continuer.")


if __name__ == "__main__":
    main()
