"""Application Streamlit – Détection de la fraude au mobile money (projet ML, sujet 3, UASZ).

Charge le Pipeline complet sauvegardé dans le carnet (section 15) : rien n'est réentraîné ici.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Détection de fraude – mobile money", page_icon="🛡️", layout="centered")

FICHIER_MODELE = Path(__file__).parent / "modele_fraude.joblib"


@st.cache_resource
def charger_modele():
    return joblib.load(FICHIER_MODELE)


def ajouter_variables(d: pd.DataFrame) -> pd.DataFrame:
    """Même calcul que dans le carnet (section 9.1)."""
    d = d.copy()
    d["heure"] = (d["step"] - 1) % 24
    solde_positif = d["oldbalanceOrg"] > 0
    d["vide_le_compte"] = ((d["amount"] >= d["oldbalanceOrg"]) & solde_positif).astype("int8")
    d["part_du_solde"] = (d["amount"] / d["oldbalanceOrg"].where(solde_positif)).fillna(0)
    return d


artefact = charger_modele()
pipeline = artefact["pipeline"]
SEUIL = artefact["seuil"]
VARIABLES = artefact["variables"]

# ------------------------------------------------------------------ En-tête
st.title("🛡️ Détection de la fraude au mobile money")
st.markdown(
    """
Cet outil estime si une transaction **TRANSFER** ou **CASH_OUT** ressemble à une fraude.
Il utilise un modèle de **gradient boosting** entraîné sur les données simulées **PaySim**
(projet de fin de module, Master 2, UASZ).

Saisissez la transaction, puis cliquez sur **Analyser**.
"""
)

# ------------------------------------------------------------------ Saisie
MAX_MONTANT = 100_000_000.0

with st.form("saisie"):
    type_tx = st.selectbox(
        "Type de transaction",
        ["TRANSFER", "CASH_OUT"],
        help="Le modèle ne couvre que ces deux types : ce sont les seuls où il y a des fraudes dans les données.",
    )
    col1, col2 = st.columns(2)
    with col1:
        montant = st.number_input(
            "Montant de la transaction (FCFA)",
            min_value=0.0, max_value=MAX_MONTANT, value=250_000.0, step=1_000.0, format="%.2f",
        )
    with col2:
        solde = st.number_input(
            "Solde de l'expéditeur avant la transaction (FCFA)",
            min_value=0.0, max_value=MAX_MONTANT, value=250_000.0, step=1_000.0, format="%.2f",
        )
    heure = st.slider("Heure de la transaction", min_value=0, max_value=23, value=12, format="%d h")
    analyser = st.form_submit_button("Analyser", type="primary")

# ------------------------------------------------------------------ Prédiction
if analyser:
    tx = pd.DataFrame([{"type": type_tx, "amount": montant, "oldbalanceOrg": solde, "step": heure + 1}])
    tx = ajouter_variables(tx)
    proba = float(pipeline.predict_proba(tx[VARIABLES])[0, 1])

    st.subheader("Résultat")
    if proba >= SEUIL:
        st.error(f"⚠️ **Transaction suspecte.** Recommandation : la suspendre et demander une confirmation au client.")
    else:
        st.success("✅ **Transaction jugée normale.**")

    c1, c2 = st.columns(2)
    c1.metric("Probabilité de fraude", f"{proba:.2%}")
    c2.metric("Seuil de blocage", f"{SEUIL:.0%}")
    st.progress(min(max(proba, 0.0), 1.0))
    st.caption(f"Probabilité exacte : {proba:.4f} (à comparer avec le carnet, section 15).")

    vide = bool(tx["vide_le_compte"].iloc[0])
    part = float(tx["part_du_solde"].iloc[0])
    st.markdown("**Ce que le modèle regarde :** surtout la part du solde utilisée et le fait que le compte soit vidé, "
                "combinées avec le montant, le solde de départ et le type de transaction.")
    if solde == 0:
        st.markdown("- Le solde de départ est nul : le modèle n'a presque aucun indice.")
    elif vide:
        st.markdown(f"- La transaction **vide le compte** (montant = {part:.0%} du solde).")
    else:
        st.markdown(f"- La transaction utilise **{part:.0%} du solde** sans le vider.")

# ------------------------------------------------------------------ Explications
st.divider()
st.subheader("Ce que fait le modèle")
st.markdown(
    f"""
- **Entrées** : type de transaction, montant, solde de l'expéditeur avant la transaction, heure.
  L'application en déduit deux indicateurs : la part du solde utilisée et le fait que le compte soit vidé.
- **Sortie** : une probabilité de fraude. Au-dessus de **{SEUIL:.2f}**, la transaction est jugée suspecte.
  Ce seuil a été choisi pour minimiser le coût pour l'opérateur (une fraude manquée coûte son montant,
  un blocage injustifié environ 500 FCFA).
"""
)

st.subheader("Performance sur le jeu de test")
st.markdown(
    """
Sur 81 727 transactions jamais vues pendant l'apprentissage (jours 24 à 31 de la simulation) :

| | Règle actuelle de l'opérateur | Ce modèle |
|---|---|---|
| Fraudes détectées | 10 sur 2 120 | **2 109 sur 2 120** |
| Clients honnêtes bloqués à tort | 0 | **1** |
| Montant perdu | 3 254,66 millions | **0,40 million** |
"""
)

st.subheader("⚠️ Limites à connaître")
st.warning(
    """
- **Données simulées.** Le score presque parfait vient d'une régularité du simulateur PaySim : l'escroc y retire
  presque toujours exactement le solde du compte. Sans cet indice, la précision tombe à 0,27.
  Sur de vraies transactions, il faut s'attendre à beaucoup plus de fausses alertes.
- **Une fraude qui ne vide pas le compte** peut passer inaperçue.
- **Un client honnête qui vide son compte** (retrait de toute sa recette, transfert de toute son épargne) peut être signalé.
- Cet outil est un **prototype pédagogique** : il ne doit pas servir à bloquer de vraies transactions sans vérification humaine.
"""
)

with st.expander("Exemples de contrôle (mêmes saisies que dans le carnet, section 15)"):
    st.markdown(
        """
| Exemple | Type | Montant | Solde avant | Heure | Probabilité dans le carnet |
|---|---|---|---|---|---|
| 1. Transfert qui vide le compte | TRANSFER | 250 000 | 250 000 | 3 h | 0,0033 (normale) |
| 2. Gros transfert (86 % du solde) | TRANSFER | 986 928,81 | 1 145 258,75 | 13 h | 0,7225 (suspecte) |
| 3. Retrait ordinaire | CASH_OUT | 50 000 | 200 000 | 14 h | 0,0041 (normale) |

Pour chacun, la « probabilité exacte » affichée sous le résultat doit être identique à celle du carnet.
"""
    )

st.caption("Projet de fin de module – Apprentissage automatique – UASZ, Master 2, 2025-2026. "
           "Mamadou Bocar Mballo, Fatou Kasse, Cheikhna Omar Ndiaye.")
