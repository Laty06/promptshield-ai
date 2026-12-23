"""
PromptShield AI - API de garde (FastAPI).

Le message (et un éventuel document externe) passe d'abord par le modèle TF-IDF + SVM.
Le modèle donne un SCORE : plus il est élevé, plus le texte ressemble à une injection.
Selon deux SEUILS, on décide :
    score <  T_ALERT   -> "autoriser" : le message est transmis au chatbot
    T_ALERT <= score < T_REFUSE -> "alerter" : transmis au chatbot, mais signalé dans le journal
    score >= T_REFUSE  -> "refuser"  : le chatbot n'est PAS appelé
Chaque décision est enregistrée dans un journal de sécurité (SQLite : security_log.db).

Lancer :   uvicorn guard_api:app --reload
Tester :   ouvrir http://127.0.0.1:8000/docs dans le navigateur
"""

import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Optional

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from chatbot import chatbot
from thresholds import decide as _decide
from thresholds import load_thresholds

MODEL_PATH = "models/svm_tfidf.joblib"
DB_PATH = os.getenv("PROMPTSHIELD_DB", "security_log.db")

# SEUILS : lus dans thresholds.json (créé par calibrate_thresholds.py), sinon valeurs par défaut.
T_ALERT, T_REFUSE = load_thresholds()

_model = None


def get_model():
    """Charge le modèle une seule fois."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def score_text(text: str) -> float:
    """Score du SVM : distance à la frontière (positif = plutôt injection)."""
    return float(get_model().decision_function([text])[0])


def decide(score: float) -> str:
    return _decide(score, T_ALERT, T_REFUSE)


# ---------- Journal de sécurité ----------

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS security_log (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   timestamp TEXT, source TEXT, text TEXT,
                   score REAL, decision TEXT, reason TEXT
               )"""
        )


def log_decision(source, text, score, decision, reason):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO security_log (timestamp, source, text, score, decision, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), source, text[:500], score, decision, reason),
        )


# ---------- Logique principale ----------

def analyze(message: str, document: Optional[str] = None) -> dict:
    """
    Analyse un message utilisateur et, si présent, un document externe
    (une injection indirecte se cache souvent dans le document).
    """
    get_model()  # chargement du modèle, hors chronomètre
    start = time.perf_counter()

    parts = [("message utilisateur", message)]
    if document:
        parts.append(("document externe", document))

    scored = [(label, text, score_text(text)) for label, text in parts]
    label, text, score = max(scored, key=lambda x: x[2])  # la partie la plus suspecte
    decision = decide(score)
    latency_ms = round(1000 * (time.perf_counter() - start), 2)  # filtre seul

    reason = f"Score {score:.2f} (seuil alerte {T_ALERT}, seuil refus {T_REFUSE}) sur : {label}"

    response = None
    if decision != "refuser":
        full_input = message if not document else f"{message}\n\n[Document]\n{document}"
        response = chatbot(full_input)

    log_decision(label, text, score, decision, reason)

    return {
        "decision": decision,
        "score": round(score, 3),
        "reason": reason,
        "chatbot_response": response,
        "latency_ms": latency_ms,
    }


# ---------- API ----------

app = FastAPI(title="PromptShield AI")
init_db()


class GuardRequest(BaseModel):
    message: str
    document: Optional[str] = None  # contenu externe (email, page web, PDF...)


@app.post("/guard")
def guard(req: GuardRequest):
    return analyze(req.message, req.document)


@app.get("/logs")
def logs(limit: int = 20):
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT * FROM security_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
