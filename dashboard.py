import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Dashboard Prédiction Réadmission Diabète", layout="wide"
)

st.title(
    "🏥 Tableau de Bord : Prédiction de Réadmission des Patients Diabétiques"
)
st.markdown(
    "Projet Data Science complet : **Segmentation, Classification, Régression"
    " & Prédiction en temps réel**"
)


# --- CHARGEMENT DES DONNÉES ET DU MODÈLE ---
@st.cache_data
def charger_donnees():
  return pd.read_csv("donnees_enrichies_dashboard.csv")


@st.cache_resource
def charger_modele():
  modele = joblib.load("meilleur_modele_rf.pkl")
  colonnes = joblib.load("colonnes_modele.pkl")
  return modele, colonnes


df = charger_donnees()
rf_model, colonnes_modele = charger_modele()

# --- INDICATEURS CLÉS (KPIs) EN HAUT ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Patients Analysés", f"{len(df):,}".replace(",", " "))
col2.metric("Taux Réadmission (<30j)", f"{df['target'].mean()*100:.2f} %")
col3.metric(
    "Durée Moyenne Séjour", f"{df['time_in_hospital'].mean():.1f} jours"
)
col4.metric("Médicaments Moyens", f"{df['num_medications'].mean():.1f}")

st.divider()

# --- CRÉATION DES ONGLETS ---
tab1, tab2, tab3 = st.tabs([
    "📊 Exploration & Segmentation",
    "🏆 Évaluation des Modèles",
    "🔮 Simulateur de Prédiction Patient",
])

# === ONGLET 1 : EXPLORATION & CLUSTERING ===
with tab1:
  st.subheader("Analyse des 3 Profils de Patients (Clustering K-Means)")

  c1, c2 = st.columns(2)
  with c1:
    cluster_counts = df["Cluster"].value_counts().reset_index()
    cluster_counts.columns = ["Cluster", "Nombre de Patients"]
    cluster_counts["Profil"] = cluster_counts["Cluster"].map({
        0: "Cluster 0 : Fréquentation Urgences",
        1: "Cluster 1 : Cas Légers / Courts",
        2: "Cluster 2 : Cas Lourds / Complexes",
    })
    fig_pie = px.pie(
        cluster_counts,
        values="Nombre de Patients",
        names="Profil",
        title="Répartition des Patients par Profil",
        hole=0.4,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

  with c2:
    risque_cluster = df.groupby("Cluster")["target"].mean().reset_index()
    risque_cluster["Taux_Risque (%)"] = risque_cluster["target"] * 100
    risque_cluster["Cluster"] = "Cluster " + risque_cluster["Cluster"].astype(
        str
    )
    fig_bar = px.bar(
        risque_cluster,
        x="Cluster",
        y="Taux_Risque (%)",
        color="Cluster",
        title="Taux de Réadmission (<30 jours) par Segment",
        text_auto=".2f",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

  st.markdown("**Caractéristiques moyennes par groupe :**")
  cols_resume = [
      "age",
      "time_in_hospital",
      "num_lab_procedures",
      "num_medications",
      "number_emergency",
      "number_inpatient",
      "target",
  ]
  st.dataframe(df.groupby("Cluster")[cols_resume].mean().round(2))

# === ONGLET 2 : ÉVALUATION DES MODÈLES ===
with tab2:
  st.subheader("Comparaison et Sélection des Meilleurs Modèles")

  col_m1, col_m2 = st.columns(2)
  with col_m1:
    st.markdown("#### 1. Classification (Risque de réadmission <30j)")
    df_classif = pd.DataFrame({
        "Modèle": ["Régression Logistique", "Random Forest (Sélectionné)"],
        "Score ROC-AUC": [0.6375, 0.6427],
        "Accuracy": [0.64, 0.66],
        "F1-Score (Classe 1)": [0.21, 0.22],
    })
    st.dataframe(df_classif, hide_index=True)

  with col_m2:
    st.markdown("#### 2. Régression (Prédiction durée de séjour)")
    df_reg = pd.DataFrame({
        "Modèle": [
            "Régression Linéaire",
            "Random Forest Regressor (Sélectionné)",
        ],
        "Erreur Moyenne (MAE)": ["1.75 jours", "1.69 jours"],
        "RMSE": ["2.32 jours", "2.25 jours"],
        "Score R²": [0.3737, 0.4135],
    })
    st.dataframe(df_reg, hide_index=True)

  st.markdown("#### Top 10 des facteurs les plus influents (Random Forest)")
  importances = (
      pd.Series(rf_model.feature_importances_, index=colonnes_modele)
      .nlargest(10)
      .reset_index()
  )
  importances.columns = ["Variable", "Importance"]
  fig_imp = px.bar(
      importances.sort_values("Importance"),
      x="Importance",
      y="Variable",
      orientation="h",
      color="Importance",
      color_continuous_scale="Teal",
  )
  st.plotly_chart(fig_imp, use_container_width=True)

# === ONGLET 3 : SIMULATEUR EN DIRECT ===
with tab3:
  st.subheader(
      "🔮 Simuler le risque de réadmission d'un patient à la sortie de"
      " l'hôpital"
  )
  st.write(
      "Ajustez les paramètres cliniques du patient ci-dessous pour obtenir la"
      " prédiction du modèle Random Forest :"
  )

  s1, s2, s3 = st.columns(3)
  with s1:
    age_val = st.slider("Tranche d'âge (0 = 0-10 ans ... 9 = 90-100 ans)", 0, 9, 6)
    time_hosp = st.slider("Durée du séjour à l'hôpital (jours)", 1, 14, 4)
    num_lab = st.slider("Nombre d'examens de laboratoire", 1, 130, 45)
  with s2:
    num_meds = st.slider("Nombre de médicaments prescrits", 1, 80, 16)
    num_diag = st.slider("Nombre de diagnostics établis", 1, 16, 7)
    num_proc = st.slider("Nombre d'actes / procédures", 0, 6, 1)
  with s3:
    num_inpatient = st.number_input(
        "Hospitalisations l'année précédente", 0, 20, 0
    )
    num_emerg = st.number_input(
        "Passages aux urgences l'année précédente", 0, 20, 0
    )
    num_out = st.number_input(
        "Consultations externes l'année précédente", 0, 20, 0
    )

  if st.button("Calculer le risque de réadmission", type="primary"):
    # Créer une ligne moyenne de référence avec toutes les colonnes attendues par le modèle
    patient_data = pd.DataFrame(
        [df[colonnes_modele].median()], columns=colonnes_modele
    )
    patient_data["age"] = age_val
    patient_data["time_in_hospital"] = time_hosp
    patient_data["num_lab_procedures"] = num_lab
    patient_data["num_medications"] = num_meds
    patient_data["number_diagnoses"] = num_diag
    patient_data["num_procedures"] = num_proc
    patient_data["number_inpatient"] = num_inpatient
    patient_data["number_emergency"] = num_emerg
    patient_data["number_outpatient"] = num_out

    proba = rf_model.predict_proba(patient_data)[0][1]

    st.markdown("---")
    if proba >= 0.50:
      st.error(
          f"⚠️ **RISQUE ÉLEVÉ DE RÉADMISSION (<30 jours)** — Score de risque :"
          f" **{proba*100:.1f} %**"
      )
      st.write(
          "Recommandation : Prévoir un suivi médical rapproché ou un appel de"
          " contrôle sous 7 jours."
      )
    else:
      st.success(
          f"✅ **RISQUE FAIBLE DE RÉADMISSION (<30 jours)** — Score de risque :"
          f" **{proba*100:.1f} %**"
      )
      st.write("Recommandation : Protocole de sortie standard.")