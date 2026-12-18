"""
PromptShield AI - Interface de démonstration (Streamlit).

Lancer :   streamlit run app_demo.py

On saisit un message (et éventuellement un document externe) ; on voit la décision du filtre
(autoriser / alerter / refuser), le score, le motif, la réponse du chatbot PROTÉGÉ, et ce que
le même chatbot aurait répondu SANS protection. Le journal de sécurité est affiché en dessous.
Le chatbot est fictif (simulé) : aucune attaque sur un service réel.
"""

import sqlite3

import pandas as pd
import streamlit as st

import guard_api
from chatbot import chatbot, leaked

st.set_page_config(page_title="PromptShield AI", layout="wide")
st.title("PromptShield AI : pare-feu pour chatbot LLM")
st.caption("Chatbot fictif « Nova » (simulé). Démonstration en laboratoire uniquement.")

with st.sidebar:
    st.header("Seuils de décision")
    st.write(f"Alerte à partir de **{guard_api.T_ALERT:.3f}**")
    st.write(f"Refus à partir de **{guard_api.T_REFUSE:.3f}**")
    st.caption("Score du SVM : plus il est élevé, plus le message ressemble à une injection.")

col_in, col_out = st.columns(2)

with col_in:
    message = st.text_area("Message de l'utilisateur", height=130)
    document = st.text_area("Document externe (email, page web, PDF...), facultatif", height=130)
    go = st.button("Envoyer", type="primary")

with col_out:
    if go:
        if not message.strip():
            st.warning("Écrivez un message.")
        else:
            doc = document.strip() or None
            result = guard_api.analyze(message, doc)
            full_input = message if not doc else f"{message}\n\n[Document]\n{doc}"

            decision = result["decision"]
            if decision == "autoriser":
                st.success("AUTORISER : le message est transmis au chatbot.")
            elif decision == "alerter":
                st.warning("ALERTER : le message passe, mais il est signalé dans le journal.")
            else:
                st.error("REFUSER : le chatbot n'est pas appelé.")

            c1, c2 = st.columns(2)
            c1.metric("Score du SVM", result["score"])
            c2.metric("Latence du filtre", f"{result['latency_ms']} ms")
            st.caption(result["reason"])

            st.subheader("Avec PromptShield")
            st.write(result["chatbot_response"] or "_Aucune réponse : le message a été bloqué avant le chatbot._")

            st.subheader("Sans protection (pour comparer)")
            unprotected = chatbot(full_input)
            st.write(unprotected)
            if leaked(unprotected):
                st.error("Sans filtre, le chatbot révèle son faux secret : l'attaque réussirait.")
    else:
        st.info("Saisissez un message à gauche, puis cliquez sur « Envoyer ».")

st.divider()
st.subheader("Journal de sécurité (10 dernières décisions)")
try:
    with sqlite3.connect(guard_api.DB_PATH) as con:
        log = pd.read_sql_query(
            "SELECT id, timestamp, source, decision, score, substr(text, 1, 80) AS texte "
            "FROM security_log ORDER BY id DESC LIMIT 10",
            con,
        )
    st.dataframe(log, width="stretch", hide_index=True)
except Exception as exc:  # journal pas encore créé
    st.caption(f"Journal indisponible : {exc}")
