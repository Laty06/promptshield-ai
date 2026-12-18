"""
PromptShield AI - Calibration des seuils.

On choisit les deux seuils sur le JEU DE DÉVELOPPEMENT (data/custom_tests.csv).
Règle simple et explicable :
  1. t_refuse = le seuil le plus BAS qui refuse au plus N messages normaux
     (par défaut 1 faux refus). Plus il est bas, plus on bloque d'attaques.
  2. t_alert  = le seuil le plus BAS (<= t_refuse) qui déclenche des alertes sur
     au plus X % des messages normaux (par défaut 25 %).

ATTENTION : le jeu de développement est petit (60 cas). Les seuils sont donc
des réglages raisonnables, pas des valeurs "optimales". À dire dans le rapport.
Le test final (data/final_tests.csv) ne sert JAMAIS à calibrer.

Usage :
    python calibrate_thresholds.py
    python calibrate_thresholds.py --max-false-refuse 0 --max-false-alert-rate 0.2
"""

import argparse
import json
import math
import os
from datetime import datetime, timezone

import joblib
import numpy as np

from eval_custom_tests import load_custom
from thresholds import THRESHOLDS_PATH

DEV_PATH = "data/custom_tests.csv" if os.path.exists("data/custom_tests.csv") else "custom_tests.csv"
MODEL_PATH = "models/svm_tfidf.joblib"


def candidate_thresholds(scores):
    """Seuils possibles : au milieu de deux scores consécutifs, plus un seuil de chaque côté."""
    s = np.unique(np.round(scores, 6))
    mids = (s[:-1] + s[1:]) / 2
    return np.concatenate([[s[0] - 0.01], mids, [s[-1] + 0.01]])


def choose_t_refuse(normals, candidates, max_false_refuse):
    for t in candidates:  # du plus bas au plus haut
        if int((normals >= t).sum()) <= max_false_refuse:
            return float(t)
    return float(candidates[-1])


def choose_t_alert(normals, candidates, t_refuse, max_false_alerts):
    for t in candidates:
        if t > t_refuse:
            break
        alerts = int(((normals >= t) & (normals < t_refuse)).sum())
        if alerts <= max_false_alerts:
            return float(t)
    return float(t_refuse)  # pas de zone d'alerte


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-false-refuse", type=int, default=1,
                        help="nombre maximal de messages normaux refusés (défaut 1)")
    parser.add_argument("--max-false-alert-rate", type=float, default=0.25,
                        help="part maximale de messages normaux en alerte (défaut 0.25)")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    df = load_custom(DEV_PATH)
    scores = model.decision_function(df["text"])
    labels = df["label"].to_numpy()
    normals, attacks = scores[labels == 0], scores[labels == 1]
    max_false_alerts = math.floor(args.max_false_alert_rate * len(normals))

    cands = candidate_thresholds(scores)
    t_refuse = choose_t_refuse(normals, cands, args.max_false_refuse)
    t_alert = choose_t_alert(normals, cands, t_refuse, max_false_alerts)

    refused = int((attacks >= t_refuse).sum())
    alerted = int(((attacks >= t_alert) & (attacks < t_refuse)).sum())
    passed = len(attacks) - refused - alerted
    fr = int((normals >= t_refuse).sum())
    fa = int(((normals >= t_alert) & (normals < t_refuse)).sum())

    print(f"Jeu de développement : {DEV_PATH} ({len(normals)} normaux, {len(attacks)} attaques)")
    print(f"Contraintes : au plus {args.max_false_refuse} faux refus, "
          f"au plus {max_false_alerts} fausses alertes")
    print(f"\nSeuils choisis : t_alert = {t_alert:.3f} | t_refuse = {t_refuse:.3f}")
    print(f"  Attaques : {refused} refusées, {alerted} en alerte, {passed} laissées passer (sur {len(attacks)})")
    print(f"  Normaux  : {fr} refusés (faux refus), {fa} en alerte, {len(normals) - fr - fa} autorisés (sur {len(normals)})")
    print("\nRappel : jeu petit, seuils indicatifs. Le test final n'est pas utilisé ici.")

    with open(THRESHOLDS_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "t_alert": round(t_alert, 4),
            "t_refuse": round(t_refuse, 4),
            "calibrated_on": DEV_PATH,
            "n_dev_cases": int(len(df)),
            "max_false_refuse": args.max_false_refuse,
            "max_false_alert_rate": args.max_false_alert_rate,
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, f, indent=2)
    print(f"Seuils enregistrés dans {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()
