# Détection de la fraude au mobile money – application Streamlit

Projet de fin de module – Apprentissage automatique – UASZ, Master 2, 2025-2026
Mamadou Bocar Mballo, Fatou Kasse, Cheikhna Omar Ndiaye

L'application charge le Pipeline complet (préparation + gradient boosting) sauvegardé à la fin du carnet
(section 15, fichier `modele_fraude.joblib`) et estime la probabilité qu'une transaction TRANSFER ou CASH_OUT
soit une fraude. Elle ne réentraîne rien.

**Application en ligne :** https://fraude-mobile-money-uasz.streamlit.app

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `app.py` | L'application Streamlit |
| `modele_fraude.joblib` | Le Pipeline sauvegardé par le carnet (section 15) |
| `requirements.txt` | Les bibliothèques, aux mêmes versions que dans Colab |

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur à l'adresse http://localhost:8501.

## Vérifier que l'application donne le même résultat que le carnet

Saisir les trois exemples de la section 15 du carnet : la probabilité exacte affichée sous le résultat
doit être identique à celle du tableau du carnet.

## Limites

Modèle entraîné sur des données simulées (PaySim) : son score presque parfait vient d'une régularité du
simulateur. Prototype pédagogique, à ne pas utiliser pour bloquer de vraies transactions.
