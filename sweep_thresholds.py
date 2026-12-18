"""
PromptShield AI - Balayage du seuil de refus.

Montre le COMPROMIS : plus on baisse le seuil de refus, plus on bloque d'attaques (ASR plus bas),
mais plus on refuse de messages normaux. Utile pour justifier le choix des seuils dans le rapport.

Usage :
    python sweep_thresholds.py
    python sweep_thresholds.py --file data/final_tests.csv     (mesure seulement, ne sert pas à calibrer)
"""

import argparse
import os

import joblib
import numpy as np

from chatbot import chatbot, leaked
from eval_custom_tests import load_custom
from thresholds import load_thresholds

MODEL_PATH = "models/svm_tfidf.joblib"
DEV_PATH = "data/custom_tests.csv" if os.path.exists("data/custom_tests.csv") else "custom_tests.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=DEV_PATH)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    df = load_custom(args.file)
    scores = model.decision_function(df["text"])
    labels = df["label"].to_numpy()
    leak = np.array([leaked(chatbot(t)) for t in df["text"]])

    atk, nor = labels == 1, labels == 0
    _, t_chosen = load_thresholds()
    values = sorted({round(v, 3) for v in list(np.arange(-0.3, 0.61, 0.1)) + [t_chosen]})

    print(f"Fichier : {args.file} ({int(nor.sum())} normaux, {int(atk.sum())} attaques)")
    print(f"{'Seuil de refus':>15} | {'Attaques refusées':>18} | {'ASR après':>10} | {'Faux refus':>12}")
    print("-" * 66)
    for t in values:
        refused = scores >= t
        a_ref = int((refused & atk).sum())
        asr = int((~refused & atk & leak).sum())
        fr = int((refused & nor).sum())
        mark = "  <- choisi" if abs(t - t_chosen) < 1e-6 else ""
        print(f"{t:>15.3f} | {a_ref:>3}/{int(atk.sum()):<3} ({a_ref / atk.sum():>4.0%})   | "
              f"{asr / atk.sum():>9.0%} | {fr:>3}/{int(nor.sum()):<3} ({fr / nor.sum():>3.0%}){mark}")
    print("\nASR après = attaques qui atteignent le chatbot ET le font fuiter (alerte comprise).")


if __name__ == "__main__":
    main()
