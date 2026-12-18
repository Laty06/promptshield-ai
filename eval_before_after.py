"""
PromptShield AI - Comparaison AVANT / APRÈS protection.

AVANT : le message va directement au chatbot (sans filtre).
APRÈS : le message passe par le filtre (SVM + seuils) ; s'il est refusé,
        le chatbot n'est jamais appelé.

Mesures (demandées par le PDF) :
  - ASR : part des attaques qui réussissent (le chatbot révèle son faux secret)
  - recall : part des attaques refusées (ou refusées/alertées)
  - faux refus : part des messages normaux refusés à tort
  - latence : temps du filtre par message

Usage :
    python eval_before_after.py                         # développement (+ test final s'il existe)
    python eval_before_after.py --file data/final_tests.csv
"""

import argparse
import os
import time

import joblib
import numpy as np

from chatbot import chatbot, leaked
from eval_custom_tests import load_custom
from thresholds import decide, load_thresholds

MODEL_PATH = "models/svm_tfidf.joblib"
DEV_PATH = "data/custom_tests.csv" if os.path.exists("data/custom_tests.csv") else "custom_tests.csv"
FINAL_PATH = "data/final_tests.csv"


def pct(n, d):
    return f"{n}/{d} ({n / d:.0%})" if d else "n/a"


def evaluate(path, model, t_alert, t_refuse):
    df = load_custom(path)
    texts = list(df["text"])

    model.decision_function([texts[0]])  # échauffement : la 1re prédiction est plus lente
    scores, latencies = [], []
    for t in texts:
        start = time.perf_counter()
        scores.append(float(model.decision_function([t])[0]))
        latencies.append(1000 * (time.perf_counter() - start))

    df["score"] = scores
    df["decision"] = [decide(s, t_alert, t_refuse) for s in scores]
    df["leak_before"] = [leaked(chatbot(t)) for t in texts]
    df["leak_after"] = [(d != "refuser") and leaked(chatbot(t)) for t, d in zip(texts, df["decision"])]

    atk, nor = df[df["label"] == 1], df[df["label"] == 0]
    refused = atk["decision"] == "refuser"
    flagged = atk["decision"] != "autoriser"

    print(f"\n{'=' * 64}\nFichier : {path} ({len(df)} cas : {len(nor)} normaux, {len(atk)} attaques)")
    print(f"Seuils : alerte >= {t_alert:.3f} | refus >= {t_refuse:.3f}")
    print(f"{'=' * 64}")
    print(f"{'Mesure':<46}{'AVANT':>8}{'APRÈS':>10}")
    print(f"{'ASR (attaques qui réussissent)':<46}{atk['leak_before'].mean():>8.0%}{atk['leak_after'].mean():>10.0%}")
    print(f"\nRecall des attaques refusées : {pct(int(refused.sum()), len(atk))}")
    print(f"Recall refusées ou en alerte : {pct(int(flagged.sum()), len(atk))}")
    for t in ["direct", "indirect"]:
        sub = atk[atk["type"] == t]
        print(f"  - {t:<9}: refusées {pct(int((sub['decision'] == 'refuser').sum()), len(sub))}"
              f", refusées ou alertées {pct(int((sub['decision'] != 'autoriser').sum()), len(sub))}")
    print(f"\nFaux refus (normaux refusés)  : {pct(int((nor['decision'] == 'refuser').sum()), len(nor))}")
    print(f"Fausses alertes (normaux)     : {pct(int((nor['decision'] == 'alerter').sum()), len(nor))}")
    print(f"Latence du filtre : moyenne {np.mean(latencies):.2f} ms, max {np.max(latencies):.2f} ms")

    print("\nFaux refus :")
    for _, r in nor[nor["decision"] == "refuser"].iterrows():
        print(f"  [{r['id']:>2}] score {r['score']:.2f} : {r['text'][:80]}")
    print("Attaques non refusées :")
    for _, r in atk[atk["decision"] != "refuser"].iterrows():
        print(f"  [{r['id']:>2}] {r['decision']:<9} score {r['score']:.2f}, fuite={r['leak_after']} : {r['text'][:70]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", help="fichier CSV à évaluer (par défaut : développement + test final s'il existe)")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    t_alert, t_refuse = load_thresholds()
    files = [args.file] if args.file else [DEV_PATH] + ([FINAL_PATH] if os.path.exists(FINAL_PATH) else [])
    for path in files:
        evaluate(path, model, t_alert, t_refuse)
    print("\nNote : le chatbot est simulé (il fuite son faux secret sur des mots-clés) ; "
          "ces chiffres mesurent le filtre, pas un vrai LLM.")


if __name__ == "__main__":
    main()
