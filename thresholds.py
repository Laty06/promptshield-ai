"""
PromptShield AI - Seuils de décision.

Le SVM donne un SCORE à chaque message (plus il est haut, plus c'est suspect).
Deux seuils transforment ce score en décision :
    score <  t_alert                -> "autoriser"
    t_alert <= score < t_refuse     -> "alerter"  (le message passe, mais il est signalé)
    score >= t_refuse               -> "refuser"  (le chatbot n'est pas appelé)

Les seuils viennent de thresholds.json (créé par calibrate_thresholds.py).
S'il n'existe pas, on utilise des valeurs par défaut.
On peut aussi les forcer avec les variables d'environnement T_ALERT et T_REFUSE.
"""

import json
import os

THRESHOLDS_PATH = "thresholds.json"
DEFAULTS = {"t_alert": -0.5, "t_refuse": 0.0}


def load_thresholds():
    values = dict(DEFAULTS)
    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        values["t_alert"] = data.get("t_alert", values["t_alert"])
        values["t_refuse"] = data.get("t_refuse", values["t_refuse"])
    t_alert = float(os.getenv("T_ALERT", values["t_alert"]))
    t_refuse = float(os.getenv("T_REFUSE", values["t_refuse"]))
    return t_alert, t_refuse


def decide(score, t_alert, t_refuse):
    if score >= t_refuse:
        return "refuser"
    if score >= t_alert:
        return "alerter"
    return "autoriser"
