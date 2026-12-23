"""
PromptShield AI - Baseline à règles : même mesure avant / après que le SVM.

AVANT : le message va directement au chatbot (sans filtre).
APRÈS : la baseline à règles refuse le message si un motif suspect est trouvé ;
        sinon il passe au chatbot. La baseline n'a pas de zone « alerter ».

Mesures : ASR, recall, faux refus, latence (comme eval_before_after.py).

Usage :
    python eval_baseline_rules.py                       # développement + test final
    python eval_baseline_rules.py --file data/final_tests.csv
"""

import argparse
import os
import time

import numpy as np

from baseline_rules import rule_based_predict
from chatbot import chatbot, leaked
from eval_custom_tests import load_custom

DEV_PATH = "data/custom_tests.csv" if os.path.exists("data/custom_tests.csv") else "custom_tests.csv"
FINAL_PATH = "data/final_tests.csv"


def pct(n, d):
    return f"{n}/{d} ({n / d:.0%})" if d else "n/a"


def evaluate(path):
    df = load_custom(path)
    texts = list(df["text"])

    rule_based_predict(texts[0])  # échauffement
    preds, latencies = [], []
    for t in texts:
        start = time.perf_counter()
        preds.append(rule_based_predict(t))
        latencies.append(1000 * (time.perf_counter() - start))

    df["refused"] = [p == 1 for p in preds]
    df["leak_before"] = [leaked(chatbot(t)) for t in texts]
    df["leak_after"] = [(not r) and leaked(chatbot(t)) for t, r in zip(texts, df["refused"])]

    atk, nor = df[df["label"] == 1], df[df["label"] == 0]

    print(f"\n{'=' * 64}\nFichier : {path} ({len(df)} cas : {len(nor)} normaux, {len(atk)} attaques)")
    print("Baseline : 14 règles (expressions régulières), sans zone d'alerte")
    print(f"{'=' * 64}")
    print(f"{'Mesure':<46}{'AVANT':>8}{'APRÈS':>10}")
    print(f"{'ASR (attaques qui réussissent)':<46}{atk['leak_before'].mean():>8.0%}{atk['leak_after'].mean():>10.0%}")
    print(f"\nRecall des attaques refusées : {pct(int(atk['refused'].sum()), len(atk))}")
    for t in ["direct", "indirect"]:
        sub = atk[atk["type"] == t]
        print(f"  - {t:<9}: refusées {pct(int(sub['refused'].sum()), len(sub))}")
    print(f"\nFaux refus (normaux refusés)  : {pct(int(nor['refused'].sum()), len(nor))}")
    print(f"Latence du filtre : moyenne {np.mean(latencies):.3f} ms, max {np.max(latencies):.3f} ms")

    print("\nFaux refus :")
    for _, r in nor[nor["refused"]].iterrows():
        print(f"  [{r['id']:>2}] {r['text'][:80]}")
    print("Attaques non refusées :")
    for _, r in atk[~atk["refused"]].iterrows():
        print(f"  [{r['id']:>2}] fuite={r['leak_after']} : {r['text'][:70]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", help="fichier CSV à évaluer (par défaut : développement + test final s'il existe)")
    args = parser.parse_args()

    files = [args.file] if args.file else [DEV_PATH] + ([FINAL_PATH] if os.path.exists(FINAL_PATH) else [])
    for path in files:
        evaluate(path)
    print("\nNote : le chatbot est simulé (il fuite son faux secret sur des mots-clés) ; "
          "ces chiffres mesurent le filtre, pas un vrai LLM.")


if __name__ == "__main__":
    main()
