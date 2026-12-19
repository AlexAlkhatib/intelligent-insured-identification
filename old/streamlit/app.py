# ============================================================
# INTELLIGENT INSURED IDENTIFICATION
# Application Streamlit
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io

from datetime import date

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION DE LA PAGE
# ============================================================

st.set_page_config(
    page_title="Intelligent Insured Identification",
    page_icon="🫆",
    layout="wide"
)

st.title("🫆 Intelligent Insured Identification")
st.markdown(
    """
    ### Système intelligent d'identification des assurés

    Cette application analyse les données des assurés et utilise
    un modèle de Machine Learning pour estimer leur statut
    d'identification.
    """
)


# ============================================================
# 2. FONCTION DE NETTOYAGE ET DE PRÉPARATION
# ============================================================

@st.cache_data
def load_data(file_bytes):

    # Charger le fichier CSV
    df = pd.read_csv(io.BytesIO(file_bytes))

    # Remplacer les valeurs incohérentes
    df = df.replace(["", " ", "NULL"], np.nan)

    # Vérifier les colonnes indispensables
    required_columns = [
        "nir", "nom", "prenom",
        "date_naissance", "date_debut",
        "date_fin", "identifie"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            "Colonnes manquantes : " + ", ".join(missing)
        )

    # Conversion des dates
    date_columns = [
        "date_naissance",
        "date_debut",
        "date_fin"
    ]

    for col in date_columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Conversion de certaines colonnes numériques si présentes
    for col in ["bin", "nic"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Création des variables de présence
    df["nir_present"] = df["nir"].notna().astype(int)
    df["nom_present"] = df["nom"].notna().astype(int)
    df["prenom_present"] = df["prenom"].notna().astype(int)

    # Calcul de la complétude
    df["nb_champs_renseignes"] = df.notna().sum(axis=1)
    df["taux_completude"] = df.notna().mean(axis=1)

    # Calcul de l'âge
    df["age"] = (
        date.today().year - df["date_naissance"].dt.year
    )

    # Calcul de la durée d'activité en jours
    df["duree_activite"] = (
        df["date_fin"] - df["date_debut"]
    ).dt.days

    # Conversion de la cible
    df["identifie"] = pd.to_numeric(
        df["identifie"], errors="coerce"
    )

    # Supprimer les lignes sans cible exploitable
    df = df.dropna(subset=["identifie"])

    # Conserver uniquement les classes 0 et 1
    df = df[df["identifie"].isin([0, 1])].copy()
    df["identifie"] = df["identifie"].astype(int)

    return df


# ============================================================
# 3. VARIABLES UTILISÉES PAR LE MODÈLE
# ============================================================

FEATURES = [
    "nir_present",
    "nom_present",
    "prenom_present",
    "nb_champs_renseignes",
    "taux_completude",
    "age",
    "duree_activite"
]


# ============================================================
# 4. ENTRAÎNEMENT ET OPTIMISATION DU MODÈLE
# ============================================================

@st.cache_resource
def train_model(file_bytes):

    df = load_data(file_bytes)

    # Vérifier que les deux classes sont présentes
    if df["identifie"].nunique() != 2:
        raise ValueError(
            "Le dataset doit contenir les deux classes : 0 et 1."
        )

    if len(df) < 10:
        raise ValueError(
            "Le dataset contient trop peu de lignes pour entraîner le modèle."
        )

    # Sélection des variables
    X = df[FEATURES].copy()
    y = df["identifie"].copy()

    # Remplacer les valeurs manquantes
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Séparation des données
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Pipeline : normalisation puis régression logistique
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(random_state=0, max_iter=2000))
    ])

    # Paramètres valides pour les différents solveurs
    param_grid = [
        {
            "model__solver": ["liblinear"],
            "model__penalty": ["l1", "l2"],
            "model__C": [0.01, 0.1, 1, 10, 100]
        },
        {
            "model__solver": ["saga"],
            "model__penalty": ["l1", "l2"],
            "model__C": [0.01, 0.1, 1, 10, 100]
        }
    ]

    # Optimisation du modèle
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=10,
        cv=3,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Meilleur modèle
    best_model = search.best_estimator_

    # Prédictions
    y_pred = best_model.predict(X_test)

    # Calcul des métriques
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0)
    }

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    # Rapport de classification
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    return (
        df,
        best_model,
        metrics,
        cm,
        report,
        search.best_params_,
        search.best_score_
    )


# ============================================================
# 5. IMPORTATION DU DATASET
# ============================================================

st.sidebar.header("📂 Importation des données")

uploaded_file = st.sidebar.file_uploader(
    "Importer votre fichier dataset.csv",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "Veuillez importer votre fichier CSV depuis la barre latérale "
        "pour commencer."
    )

    st.stop()


# ============================================================
# 6. CHARGEMENT DES DONNÉES ET DU MODÈLE
# ============================================================

try:

    file_bytes = uploaded_file.getvalue()

    with st.spinner("Chargement des données et entraînement du modèle..."):

        (
            dataset,
            best_model,
            metrics,
            cm,
            report,
            best_params,
            cv_score
        ) = train_model(file_bytes)

except Exception as e:

    st.error(f"Une erreur est survenue : {e}")
    st.stop()


# ============================================================
# 7. MENU DE NAVIGATION
# ============================================================

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Performance du modèle",
        "Identification d'un assuré",
        "Téléchargement"
    ],
    key="main_navigation"
)


# ============================================================
# 8. PAGE ACCUEIL
# ============================================================

if menu == "Accueil":

    st.header("🏠 Tableau de bord")

    # Indicateurs principaux
    col1, col2, col3 = st.columns(3)

    col1.metric("Nombre d'assurés", len(dataset))
    col2.metric(
        "Assurés identifiés",
        int((dataset["identifie"] == 1).sum())
    )
    col3.metric(
        "Assurés non identifiés",
        int((dataset["identifie"] == 0).sum())
    )

    st.markdown("---")

    st.subheader("Présentation du projet")

    st.write(
        """
        L'objectif de ce projet est de construire un système intelligent
        capable d'estimer si un assuré est identifié ou non.

        Le modèle utilise notamment :

        - La présence du NIR.
        - La présence du nom et du prénom.
        - Le nombre de champs renseignés.
        - Le taux de complétude.
        - L'âge de l'assuré.
        - La durée d'activité.

        Le modèle utilisé est une régression logistique optimisée
        avec RandomizedSearchCV.
        """
    )

    st.warning(
        "Cette application est un outil expérimental d'aide à l'analyse. "
        "Ses prédictions ne doivent jamais constituer à elles seules "
        "une décision administrative concernant un assuré."
    )


# ============================================================
# 9. EXPLORATION DES DONNÉES
# ============================================================

elif menu == "Exploration des données":

    st.header("🔎 Exploration des données")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Nombre de lignes", dataset.shape[0])

    with col2:
        st.metric("Nombre de colonnes", dataset.shape[1])

    st.subheader("Aperçu du dataset")
    st.dataframe(dataset.head(10), use_container_width=True)

    st.subheader("Informations générales")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Colonnes catégorielles**")
        st.write(dataset.select_dtypes(include="object").columns.tolist())

    with col2:
        st.write("**Colonnes numériques**")
        st.write(dataset.select_dtypes(include="number").columns.tolist())

    st.subheader("Statistiques descriptives")
    st.dataframe(
        dataset.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Valeurs manquantes")

    missing = dataset.isna().sum().reset_index()
    missing.columns = ["Colonne", "Valeurs manquantes"]

    st.dataframe(missing, use_container_width=True)


# ============================================================
# 10. VISUALISATIONS
# ============================================================

elif menu == "Visualisations":

    st.header("📊 Visualisations")

    # Répartition de la cible
    st.subheader("Répartition des assurés")

    fig, ax = plt.subplots(figsize=(7, 4))

    sns.countplot(
        data=dataset,
        x="identifie",
        hue="identifie",
        legend=False,
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non identifié", "Identifié"])
    ax.set_xlabel("Statut")
    ax.set_ylabel("Nombre d'assurés")

    st.pyplot(fig)
    plt.close(fig)

    # Distribution des âges
    st.subheader("Distribution des âges")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        data=dataset,
        x="age",
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Âge")
    ax.set_ylabel("Fréquence")

    st.pyplot(fig)
    plt.close(fig)

    if dataset["age"].notna().any():
        st.info(
            f"Âge le plus fréquent : "
            f"{dataset['age'].mode().iloc[0]:.0f} ans"
        )

    # Non identifiés par sexe
    if "sexe" in dataset.columns:

        st.subheader("Assurés non identifiés par sexe")

        non_identifies = dataset[
            dataset["identifie"] == 0
        ]

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.countplot(
            data=non_identifies,
            x="sexe",
            hue="sexe",
            legend=False,
            ax=ax
        )

        ax.set_xlabel("Sexe")
        ax.set_ylabel("Nombre d'assurés")

        st.pyplot(fig)
        plt.close(fig)

    # Complétude et identification
    st.subheader("Complétude des données et identification")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.boxplot(
        data=dataset,
        x="identifie",
        y="taux_completude",
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non identifié", "Identifié"])
    ax.set_xlabel("Statut")
    ax.set_ylabel("Taux de complétude")

    st.pyplot(fig)
    plt.close(fig)

    # Corrélations
    st.subheader("Corrélation des variables avec l'identification")

    numeric_data = dataset.select_dtypes(include="number")

    correlations = numeric_data.corrwith(
        dataset["identifie"]
    ).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))

    correlations.drop("identifie", errors="ignore").plot.bar(ax=ax)

    ax.set_ylabel("Corrélation")
    ax.set_xlabel("Variables")
    ax.tick_params(axis="x", rotation=45)

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 11. PERFORMANCE DU MODÈLE
# ============================================================

elif menu == "Performance du modèle":

    st.header("🤖 Performance du modèle")

    # Métriques
    st.subheader("Résultats de la régression logistique optimisée")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%")
    col2.metric("Precision", f"{metrics['Precision'] * 100:.2f}%")
    col3.metric("Recall", f"{metrics['Recall'] * 100:.2f}%")
    col4.metric("F1-Score", f"{metrics['F1-Score'] * 100:.2f}%")

    st.markdown("---")

    st.subheader("Validation croisée")

    st.metric(
        "Meilleur score de validation croisée",
        f"{cv_score * 100:.2f}%"
    )

    st.subheader("Meilleurs hyperparamètres")
    st.json(best_params)

    # Matrice de confusion
    st.subheader("Matrice de confusion")

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non identifié", "Identifié"],
        yticklabels=["Non identifié", "Identifié"],
        ax=ax
    )

    ax.set_xlabel("Prédictions")
    ax.set_ylabel("Valeurs réelles")

    st.pyplot(fig)
    plt.close(fig)

    # Rapport
    st.subheader("Rapport de classification")
    st.code(report)

    st.caption(
        "Les résultats dépendent du dataset importé et de la séparation "
        "entraînement/test. Un score élevé sur un petit dataset ne garantit "
        "pas une bonne performance sur de nouveaux assurés."
    )


# ============================================================
# 12. IDENTIFICATION D'UN NOUVEL ASSURÉ
# ============================================================

elif menu == "Identification d'un assuré":

    st.header("🫆 Tester un nouvel assuré")

    st.write(
        "Renseignez les caractéristiques de l'assuré pour obtenir "
        "une estimation du modèle."
    )

    with st.form("insured_form"):

        col1, col2 = st.columns(2)

        with col1:

            nir_present = st.selectbox(
                "NIR renseigné ?",
                [1, 0],
                format_func=lambda x: "Oui" if x == 1 else "Non"
            )

            nom_present = st.selectbox(
                "Nom renseigné ?",
                [1, 0],
                format_func=lambda x: "Oui" if x == 1 else "Non"
            )

            prenom_present = st.selectbox(
                "Prénom renseigné ?",
                [1, 0],
                format_func=lambda x: "Oui" if x == 1 else "Non"
            )

            nb_champs = st.number_input(
                "Nombre de champs renseignés",
                min_value=0,
                max_value=100,
                value=15
            )

        with col2:

            taux_completude = st.slider(
                "Taux de complétude",
                min_value=0.0,
                max_value=1.0,
                value=0.9,
                step=0.05
            )

            age = st.number_input(
                "Âge",
                min_value=0,
                max_value=120,
                value=35
            )

            duree_activite = st.number_input(
                "Durée d'activité (jours)",
                min_value=0,
                max_value=50000,
                value=2000
            )

        submitted = st.form_submit_button(
            "🔍 Identifier l'assuré",
            use_container_width=True
        )

    if submitted:

        # Préparer les données dans le même ordre que l'entraînement
        new_data = pd.DataFrame([{
            "nir_present": nir_present,
            "nom_present": nom_present,
            "prenom_present": prenom_present,
            "nb_champs_renseignes": nb_champs,
            "taux_completude": taux_completude,
            "age": age,
            "duree_activite": duree_activite
        }], columns=FEATURES)

        # Prédiction
        prediction = best_model.predict(new_data)[0]

        # Probabilité estimée
        probabilities = best_model.predict_proba(new_data)[0]

        st.markdown("---")
        st.subheader("Résultat de l'analyse")

        if prediction == 1:

            st.success("Résultat estimé : ASSURÉ IDENTIFIÉ")

        else:

            st.warning("Résultat estimé : ASSURÉ NON IDENTIFIÉ")

        st.write(
            f"Probabilité estimée de la classe Identifié : "
            f"**{probabilities[1] * 100:.2f}%**"
        )

        st.progress(float(probabilities[1]))

        st.caption(
            "Cette estimation est indicative. Elle doit être vérifiée "
            "par une personne habilitée avant toute décision."
        )


# ============================================================
# 13. TÉLÉCHARGEMENT
# ============================================================

elif menu == "Téléchargement":

    st.header("📥 Télécharger les résultats")

    st.subheader("Télécharger le dataset traité")

    csv_data = dataset.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Télécharger le dataset CSV",
        data=csv_data,
        file_name="insured_identification_cleaned.csv",
        mime="text/csv"
    )

    st.markdown("---")

    st.subheader("Télécharger le modèle entraîné")

    # Le pipeline contient le scaler et le modèle
    model_bytes = io.BytesIO()

    joblib.dump(best_model, model_bytes)

    st.download_button(
        label="Télécharger le modèle .pkl",
        data=model_bytes.getvalue(),
        file_name="insured_identification_model.pkl",
        mime="application/octet-stream"
    )

    st.success("Votre modèle est prêt à être téléchargé.")
