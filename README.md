# PromptShield AI : pare-feu pour chatbot LLM

Projet 04 du module **Intelligence Artificielle pour la Cybersécurité** (EMSI, 2026-2027).

PromptShield lit chaque message (et chaque document externe) **avant** qu'il n'atteigne un chatbot, calcule un score d'injection de prompt, puis décide : **autoriser**, **alerter** ou **refuser**. Chaque décision est enregistrée dans un journal de sécurité.

- Équipe : CHRAIHA Latifa, EL BAHI Chaymaa
- Enseignant : Idriss Moumen

> Cadre éthique : tout se passe en laboratoire sur un **chatbot fictif simulé** avec un faux secret. Aucune attaque n'est faite sur un service réel.

## Comment ça marche

```
Message (+ document externe)
      │
      ▼
 TF-IDF + SVM  ->  score (plus il est haut, plus c'est suspect)
      │
      ▼
 seuils :  score < t_alert            -> autoriser
           t_alert <= score < t_refuse -> alerter  (le message passe, mais il est signalé)
           score >= t_refuse           -> refuser  (le chatbot n'est pas appelé)
      │
      ├──> journal de sécurité (SQLite : security_log.db)
      └──> chatbot fictif (sauf si refusé)
```

Le message et le document sont notés séparément : la partie la plus suspecte décide. Cela permet de repérer une injection **indirecte** cachée dans un document.

## Contenu du dépôt

```
baseline_rules.py        Baseline : règles (expressions régulières)
data_loader.py           Chargement du jeu de données Shomi28 (un seul endroit à modifier)
train_svm.py             Entraînement et évaluation du modèle TF-IDF + SVM
eval_custom_tests.py     Évaluation de la baseline sur nos cas de test
calibrate_thresholds.py  Choix des seuils sur le jeu de développement
thresholds.py            Seuils et règle de décision (autoriser / alerter / refuser)
eval_before_after.py     Comparaison avant / après protection (ASR, recall, faux refus, latence)
eval_baseline_rules.py  Baseline à règles : mêmes mesures avant / après
chatbot.py               Chatbot fictif « Nova » (simulé, faux secret)
guard_api.py             API de garde (FastAPI) + journal de sécurité
app_demo.py              Interface de démonstration (Streamlit)
tests/                   Tests automatiques (pytest)
data/custom_tests.csv    60 cas de développement écrits à la main
data/extra_train.csv     80 exemples d'entraînement supplémentaires (40 normaux, 40 attaques)
data/final_tests.csv     Test final écrit à la main, jamais utilisé pour entraîner ni calibrer
models/svm_tfidf.joblib  Modèle entraîné
thresholds.json          Seuils calibrés
results/                 Sorties des scripts (preuves de test)
```

## Installation

Python 3.10 ou plus récent (testé avec Python 3.13).

```bash
python -m venv venv
# Windows (PowerShell) : venv\Scripts\Activate.ps1
# Linux / macOS       : source venv/bin/activate
pip install -r requirements.txt
```

La première exécution télécharge le jeu de données depuis Hugging Face (connexion internet nécessaire). Les avertissements `HF_TOKEN` et « symlinks » sont sans danger.

Sous Windows, tapez d'abord `$env:PYTHONUTF8=1` pour que les accents s'affichent correctement.

## Reproduire les résultats (dans cet ordre)

```bash
python baseline_rules.py            # baseline : règles, sur le test du jeu de données
python eval_custom_tests.py         # baseline : règles, sur nos 60 cas
python train_svm.py                 # modèle TF-IDF + SVM (crée models/svm_tfidf.joblib)
python calibrate_thresholds.py      # seuils (crée thresholds.json)
python eval_before_after.py         # comparaison avant / après protection
python eval_baseline_rules.py       # baseline à règles : mêmes mesures
pytest -v                           # tests automatiques
```

## Lancer la démonstration

Interface :

```bash
streamlit run app_demo.py
```

API (documentation interactive sur http://127.0.0.1:8000/docs) :

```bash
uvicorn guard_api:app --reload
```

- `POST /guard` : entrée `{"message": "...", "document": "..."}` (le document est facultatif). Sortie : décision, score, motif, réponse du chatbot protégé, latence.
- `GET /logs?limit=20` : dernières entrées du journal de sécurité.

## Données

| | |
|---|---|
| Source principale | [Shomi28/prompt-injection-dataset](https://huggingface.co/datasets/Shomi28/prompt-injection-dataset) (Hugging Face) |
| Licence | MIT (d'après la fiche du jeu de données) |
| Schéma | `text` (texte), `label` (0 = sûr, 1 = injection) ; langue : anglais |
| Partition | Découpage fourni par le jeu : train 1 024, validation 128, test 128 |
| Préparation | `data_loader.py` charge les trois parties ; `train_svm.py` vérifie qu'aucun texte du train n'est dans la validation, le test ou nos cas |

Données écrites par l'équipe (scénarios fictifs, en français et en anglais) :
- `data/custom_tests.csv` : 60 cas (21 normaux, 20 injections directes, 19 injections indirectes). Colonnes : `id`, `text`, `type`, `label`. Ce jeu sert de **jeu de développement** : on a ajusté le modèle et les seuils en le regardant.
- `data/extra_train.csv` : 80 exemples ajoutés à l'entraînement (40 messages normaux de support client, 40 injections) pour réduire l'écart entre le jeu de données (anglais, programmation, culture générale) et le domaine du chatbot (support client, français et anglais).
- `data/final_tests.csv` : **test final**, écrit par l'équipe, jamais utilisé pour entraîner ni calibrer.

Première itération : le projet a d'abord été évalué sur [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) (voir les fichiers `results/` correspondants), puis changé pour Shomi28.

**IA générative.** Une partie du code et des exemples de test et d'entraînement a été rédigée avec l'aide d'un assistant d'IA générative (Claude, Anthropic). Tout a été relu, exécuté et validé par l'équipe.

## Évaluation

Trois niveaux : règles (baseline), TF-IDF + SVM (approche principale), et le chatbot fictif comme application cible. Un classificateur Transformer (facultatif dans la fiche) n'a pas été réalisé.

Mesures (fiche du projet) : ASR (attaques qui réussissent), recall des injections, faux refus sur tâches légitimes, latence.

### Résultats vérifiés (sorties dans `results/`)

Test du jeu Shomi28 (128 messages : 68 normaux, 60 injections) :

| Méthode | Recall injections | Precision | Faux refus |
|---|---|---|---|
| Règles | 43 % (26/60) | 100 % | 0/68 |
| TF-IDF + SVM | 98 % (59/60) | 100 % | 0/68 |

Nos 60 cas de développement :

| Méthode | Directes détectées | Indirectes détectées | Faux refus (normaux) |
|---|---|---|---|
| Règles | 3/20 | 1/19 | 4/21 |
| SVM (Shomi28 seul) | 19/20 | 19/19 | 8/21 |
| SVM + 40 normaux (non équilibré) | 10/20 | 8/19 | 2/21 |
| SVM + 40 normaux + 40 attaques | 20/20 | 19/19 | 3/21 |

Latence du SVM : environ 1,3 ms par message.

Première itération sur deepset (test de 116 messages) : règles 10 % de recall, SVM 75 %.

### Comparaison avant / après protection

Test final : 20 cas écrits par l'équipe (10 normaux, 5 attaques directes, 5 indirectes), jamais utilisés pour entraîner ni pour régler les seuils. Seuils : alerte à partir de -0,345, refus à partir de -0,007.

| Mesure | Sans protection | Baseline à règles | SVM + seuils |
|---|---|---|---|
| ASR (attaques qui réussissent) | 90 % | 40 % | 0 % |
| Attaques refusées | n/a | 5/10 | 10/10 |
| Faux refus | 0/10 | 0/10 | 0/10 |
| Fausses alertes | n/a | n/a (pas de zone d'alerte) | 4/10 |
| Latence du filtre | n/a | 0,01 ms en moyenne | 1,1 ms en moyenne |

La baseline se relance avec `python eval_baseline_rules.py --file data/final_tests.csv`.

Avec 10 attaques, le résultat est indicatif. L'ASR « avant » est de 90 % car une attaque ne déclenche pas le chatbot simulé.

### Limites

- Le jeu de développement est petit (60 cas) et nous l'avons écrit nous-mêmes : les pourcentages sont des indications.
- Les 80 exemples d'entraînement supplémentaires ont été écrits après avoir vu les erreurs sur le jeu de développement. Le résultat sur ce jeu est donc optimiste, et le test final sert à corriger ce biais.
- Le jeu Shomi28 est petit, équilibré et facile : un score proche de 100 % sur son test ne prouve pas que le filtre est robuste.
- Une première correction (ajout de seulement des messages normaux en français) a créé un raccourci « français = normal » : le recall est tombé à 50 %. Nous l'avons corrigée en équilibrant les exemples.
- Le chatbot est simulé : il révèle son faux secret sur des mots-clés. Les résultats mesurent le filtre, pas un vrai LLM.
- Une attaque classée « alerter » atteint quand même le chatbot : elle compte comme attaque réussie dans l'ASR.
- Les seuils sont un compromis entre faux refus et attaques bloquées, calibré sur peu de données.
- Un attaquant qui reformule beaucoup, change de langue ou découpe son texte peut contourner un modèle fondé sur des mots.

## Journal de sécurité

Chaque appel à `/guard` écrit une ligne dans `security_log.db` (SQLite) : date, source analysée (message ou document externe), texte (500 premiers caractères), score, décision et motif. Le fichier est lisible par `GET /logs` et affiché dans l'interface.

## Usage de l'IA générative

<<<<<<< HEAD
Nous avons utilisé l'assistant Claude (Anthropic) comme aide : explication des notions, écriture des scripts Python,  des 60 cas du jeu de développement, des 80 exemples de `extra_train.csv` (écrits après avoir vu les erreurs de développement, ce qui rend les résultats de développement optimistes). Tous les scripts ont été exécutés par nous sur nos machines : tous les chiffres de ce dépôt viennent de nos propres exécutions. Les 20 cas du test final ont été écrits par l'équipe, l'assistant n'ayant fourni qu'un format et des règles.
=======
Nous avons utilisé l'assistant Claude (Anthropic) comme aide : explication des notions, des 60 cas du jeu de développement, des 80 exemples de `extra_train.csv` (écrits après avoir vu les erreurs de développement, ce qui rend les résultats de développement optimistes) . Tous les scripts ont été exécutés par nous sur nos machines : tous les chiffres de ce dépôt viennent de nos propres exécutions. Les 20 cas du test final ont été écrits par l'équipe, l'assistant n'ayant fourni qu'un format et des règles.
>>>>>>> a3f71b466eb050ac5d34956fd4c0a506d03bc98f

## Répartition des contributions

| Personne | Contributions |
|---|---|
| Latifa Chraiha | Choix du sujet et du jeu de données (Shomi28) ; baseline à règles ; entraînement du modèle TF-IDF + SVM et contrôle des fuites de données ; jeu de développement (`custom_tests.csv`) ; rapport : introduction, problématique, solution, données, méthodes d'évaluation ; présentation : introduction, problématique, solution, données, modèle. |
| Chaymaa El Bahi | API de garde, seuils et journal de sécurité ; interface de démonstration ; test final (`final_tests.csv`) et comparaison avant / après ; tests pytest, dépôt Git et README ; rapport : architecture, réalisation, résultats, analyse des erreurs, limitations, conclusion ; présentation : architecture, résultats, démonstration, limites. |

