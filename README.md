# 🫆 Intelligent Insured Identification

**Prédire l'exploitabilité d'un dossier assuré — classification binaire appliquée à la qualité des données.**

Un dossier du répertoire de carrière est *exploitable* si l'assuré peut être identifié de façon fiable.
Ce projet apprend à distinguer automatiquement les dossiers **identifiés** des dossiers **non identifiés**
(NIR absent ou invalide, identité incomplète, adresse manquante, dates incohérentes) à partir de
**signaux de qualité** — jamais à partir de l'identité des personnes.

| | |
|---|---|
| **Données** | 4 000 dossiers **entièrement synthétiques** (`dataset.csv`) |
| **Cible** | `identifie` (1 = exploitable, 0 = à corriger) — 66,8 % / 33,2 % |
| **Modèle retenu** | Random Forest (300 arbres, `min_samples_leaf=2`, `class_weight` équilibré) |
| **Performance (test)** | Accuracy **90,8 %** · F1 macro **0,895** · ROC AUC **0,949** |
| **Apport métier** | contrôler **10 %** des dossiers détecte **30 %** des dossiers dégradés |

---

## 📌 Contexte

Lors de mon alternance à la **CNAV (Caisse Nationale d'Assurance Vieillesse)**, j'ai identifiée une problématique clé autour du **RGCU (Répertoire de Gestion des Carrières Unique)** :

> la **qualité et la complétude des données assurés**, essentielles à leur identification et à leur
> exploitation.

Ce projet est la **concrétisation technique** de l'idée proposée dans mon mémoire : utiliser
l'intelligence artificielle non pas pour remplacer la règle métier, mais pour la **reproduire de
façon robuste, graduée et priorisable**.

## 🎯 Objectif

Déterminer automatiquement si un assuré est :

* ✅ **Identifié** → données complètes, cohérentes et exploitables ;
* ❌ **Non identifié** → données manquantes, incohérentes ou insuffisantes.

Le problème traité est donc une **classification binaire appliquée à la qualité des données**, avec
une contrainte forte : produire une **probabilité**, pas seulement un verdict, afin de pouvoir
**trier les dossiers à contrôler**.

## 🧠 Approche

Plutôt qu'une règle statique du type « NIR présent ? », le projet combine :

* la **complétude** des données (par bloc : identité, carrière) ;
* la **validité** des identifiants (clé de contrôle du NIR mod 97, format BIN/NIC) ;
* la **cohérence** (NIR vs lieu de naissance, dates de contrat, dates plausibles) ;
* un **score qualité composite** lisible par un gestionnaire.

### 🔎 Interprétation métier de la cible

Le NIR est une condition **suffisante mais non nécessaire** d'identification :

* un NIR valide permet une identification unique et fiable ;
* en son absence, l'identité (nom, prénom, date et lieu de naissance) complétée par une adresse
  permet encore d'identifier la personne, avec une confiance plus faible ;
* **nuance importante observée dans les données** : un NIR valide ne suffit que si la date de
  naissance est exploitable. 7,9 % des NIR valides ont une date inexploitable, et **aucun** de ces
  dossiers n'est identifiable — sans date de naissance, pas d'âge de liquidation, donc pas de carrière
  calculable. C'est cette conjonction (`nir_valide` **et** `ddn_valide`) que le modèle a apprise.

Cette structure **conjonctive** (le NIR *ou* un bloc identité complet) est le cœur du problème
modélisé : elle est non linéaire, ce qui explique l'avantage des modèles à arbres sur la régression
logistique.

## 📊 Le jeu de données

⚠️ **Les données sont entièrement fictives.** Elles sont générées par `generate_dataset.py`
(graine 42) pour simuler des cas réalistes : dossiers complets, partiels et dégradés. Elles ne
représentent **en aucun cas** les données réelles du RGCU.

`dataset.csv` — 4 000 lignes × 17 colonnes :

| Colonne | Type | Description |
|---|---|---|
| `nom`, `prenom`, `sexe` | texte | état civil (utilisé **uniquement** pour mesurer la présence) |
| `date_naissance`, `lieu_naissance` | texte | date ISO ou format dégradé (`31/02/1985`, `inconnu`) |
| `adresse`, `commune`, `pays` | texte | résidence |
| `nir` | **texte** | 15 chiffres, parfois masqué (`X`), tronqué, avec espaces ou clé erronée |
| `organisme`, `regime` | texte | affiliation (CPAM, MSA, RSI, CNAV…) |
| `employeur`, `bin`, `nic` | texte | établissement employeur (BIN 5 chiffres, NIC 3 chiffres) |
| `date_debut`, `date_fin` | texte | période de carrière (`date_fin` vide = contrat en cours) |
| **`identifie`** | entier | **cible** : 1 = exploitable, 0 = à corriger |

La cible n'est pas une simple copie d'une colonne : elle résulte d'une **règle métier probabiliste**
qui reproduit la décision d'un gestionnaire, avec un **bruit irréductible** (arbitrages humains,
homonymies, pièces justificatives). C'est ce bruit qui empêche d'atteindre 100 % et qui rend
l'évaluation réaliste.

```bash
python generate_dataset.py     # régénère dataset.csv à l'identique (graine 42)
```

## 🧪 Méthodologie

Le notebook `intelligent-insured-identification.ipynb` suit un pipeline complet et commenté :

| # | Étape | Contenu |
|---|---|---|
| 1 | **Audit** | types, complétude, anomalies de saisie, doublons |
| 2 | **EDA** | cible, valeurs manquantes, motifs de manque, présence par classe, catégories |
| 3 | **Nettoyage** | dates ISO strictes, distinction *absent / mal saisi*, validation NIR et BIN/NIC |
| 4 | **Feature engineering** | 4 familles + score qualité composite |
| 5 | **Visualisations** | corrélations, carte de décision NIR × identité, distributions |
| 6 | **Modélisation** | régression logistique, arbre, Random Forest, gradient boosting |
| 7 | **Évaluation** | validation croisée 5-fold, ROC/PR, seuil métier, calibration |
| 8 | **Interprétabilité** | importance native + permutation, analyse d'erreurs, gains cumulés |
| 9 | **Industrialisation** | optimisation, test sur nouveaux dossiers, sauvegarde `model.pkl` |

## ⚙️ Feature engineering

| Famille | Variables | Intuition |
|---|---|---|
| **NIR** | `nir_valide`, `nir_cle_valide`, `nir_mois_valide`, `nir_dept_coherent`, `nir_masque`, `nir_present` | le NIR est un identifiant **auto-contrôlé** (clé mod 97) : on peut vérifier sa validité sans base externe |
| **Identité** | `bloc_identite_complet`, `adresse_complete`, `ddn_valide`, `*_present` | l'identité est une **conjonction** de champs, pas une somme |
| **Complétude** | `nb_champs_identite` (0-6), `nb_champs_carriere` (0-7), `taux_completude`, `taux_completude_identite` | un dossier vide ne peut pas être identifié |
| **Cohérence / temporel** | `age`, `duree_activite_annees`, `anciennete_debut_annees`, `contrat_en_cours`, `nb_incoherences` | des dates impossibles signalent une saisie douteuse |
| **Synthèse** | `score_qualite` (0-100) | NIR 45 %, identité 25 %, adresse 18 %, carrière 12 %, moins 10 points par incohérence |

### 🚨 Trois règles anti-fuite

1. **Aucun identifiant brut en entrée** : ni `nom`, ni `prénom`, ni `nir` — uniquement des
   indicateurs de présence, de validité et de cohérence (bonne pratique statistique **et**
   minimisation RGPD).
2. **La complétude est calculée sur une liste explicite de 16 champs**, cible exclue. Le notebook
   d'origine utilisait `dataset.notna().sum(axis=1)` sur tout le DataFrame : un dossier vide
   apparaissait rempli à 5,9 % et l'indicateur changeait à chaque variable ajoutée.
3. **Aucune statistique apprise sur le test** : imputation, standardisation et encodage sont dans un
   `Pipeline`, ajustés sur le train uniquement, à l'intérieur de la validation croisée.

Le notebook documente aussi la **circularité résiduelle** : une règle à une seule variable
(`nir_valide`) atteint déjà 81,4 % d'accuracy, et un simple drapeau de complétude identité 86,1 %. Le modèle ne « découvre » donc pas un phénomène
naturel — il **généralise une règle métier** et en estime l'incertitude. C'est assumé et discuté.

## 📈 Résultats

### Comparaison des modèles (validation croisée 5-fold sur le train)

| Modèle | F1 macro | ROC AUC | PR AUC (classe 0) | Écart-type F1 |
|---|---|---|---|---|
| **Random Forest** | **0,882** | **0,942** | 0,926 | 0,007 |
| Gradient Boosting (Hist) | 0,878 | 0,937 | 0,921 | 0,010 |
| Arbre de décision | 0,875 | 0,941 | 0,916 | 0,016 |
| Régression logistique | 0,863 | 0,939 | 0,926 | 0,005 |

Tous les modèles tiennent dans une fourchette étroite : **le plafond vient des données, pas de
l'algorithme**. L'avantage des ensembles confirme le caractère non linéaire de la règle métier.

### Performance détaillée sur le jeu de test (800 dossiers, seuil 0,55)

| Métrique | Random Forest (retenu) |
|---|---|
| Accuracy | **0,908** |
| Balanced accuracy | 0,895 |
| F1 macro | **0,895** |
| Précision / rappel classe 0 (non identifié) | 0,863 / 0,857 |
| Précision / rappel classe 1 (identifié) | 0,929 / 0,933 |
| ROC AUC | **0,949** |
| PR AUC (classe 0) | 0,935 |
| Score de Brier | 0,068 |

La variante optimisée (500 arbres, `max_depth=12`) obtient 0,906 d'accuracy et 0,893 de F1 macro :
les deux versions sont **indiscernables**, l'écart étant inférieur à la variabilité entre plis. Le
modèle non optimisé est retenu par **parcimonie** ; l'optimisation est documentée à titre de
vérification (elle montre que le réglage fin n'est pas le levier).

Matrice de confusion au seuil métier : **227** dossiers dégradés détectés, **38** laissés passer
(risque résiduel), **36** dossiers sains envoyés à tort en contrôle, **499** validés correctement.

### Le seuil est un choix métier

Les deux erreurs n'ont pas le même coût : valider un dossier dégradé est un **risque** (paiement
indû, carrière erronée), envoyer un bon dossier en contrôle n'est qu'un **coût de traitement**.

Le seuil est donc fixé à **0,55** pour garantir **85 % de rappel sur la classe 0**, ce qui porte la
précision à **86 %** et envoie **32,9 %** des dossiers en contrôle. Le modèle transforme ainsi une
revue exhaustive en **file de travail priorisée** — et le seuil reste réglable selon la capacité de
contrôle, ce qu'une règle binaire ne permet pas.

### Modèle vs règle experte

| Approche | Accuracy | F1 macro | Précision (0) | Rappel (0) |
|---|---|---|---|---|
| Règle experte déterministe | 0,851 | 0,831 | 0,785 | 0,758 |
| **Random Forest** | **0,908** | **0,895** | **0,863** | **0,857** |

La règle experte est plus stricte : elle ne valide que les dossiers irréprochables, donc elle
**laisse passer davantage de dossiers dégradés**. Le modèle apporte environ **+0,06 de F1 macro** et,
surtout, une **probabilité calibrée** exploitable pour la priorisation.

### Ce qui explique l'identification

Par importance par permutation et importance native, le trio de tête est :

1. **`ddn_valide`** — une date de naissance exploitable est la condition de base ;
2. **`bloc_identite_complet`** — la conjonction nom + prénom + date + (sexe ou lieu) ;
3. **`nir_cle_valide`** — la validité structurelle du NIR.

Suivent les variables de complétude, puis l'adresse. À l'inverse, **l'âge, le sexe, le régime et
l'organisme ont une importance quasi nulle** : le problème est un problème de **qualité de saisie**,
pas de segmentation métier. Le levier d'amélioration est donc à la source : qualité de saisie du NIR
et du bloc identité.

### 💼 Apport opérationnel

![Gains cumulés](figures/17_gains_cumules.png)

En triant les dossiers par probabilité décroissante d'être non identifiés :

| Charge de contrôle | Dossiers dégradés traités | Précision de la file |
|---|---|---|
| 10 % des dossiers | **30 %** des cas dégradés | 100 % |
| 20 % des dossiers | **60 %** des cas dégradés | 100 % |
| 33 % des dossiers (seuil 0,55) | 86 % des cas dégradés | 87 % |

À effectif de gestion constant, le modèle **multiplie par trois** le nombre de dossiers dégradés
traités par rapport à un contrôle aléatoire.

## 🖼️ Quelques visualisations

Toutes les figures sont régénérées dans `figures/` à chaque exécution du notebook.

| Cible et complétude | Carte de décision NIR × identité |
|---|---|
| ![Répartition](figures/01_repartition_cible.png) | ![Carte de décision](figures/10_carte_decision.png) |

| Comparaison des modèles | Matrice de confusion |
|---|---|
| ![Comparaison](figures/11_comparaison_cv.png) | ![Confusion](figures/14_confusion.png) |

Chaque figure du notebook est suivie d'une **interprétation rédigée**, avec les valeurs exactes
calculées à l'exécution.

## 🛠️ Installation et reproduction

```bash
# 1. Environnement
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 2. (optionnel) régénérer le jeu de données
python generate_dataset.py

# 3. Exécuter le notebook
jupyter notebook intelligent-insured-identification.ipynb
# ou, sans interface :
jupyter nbconvert --to notebook --execute --inplace intelligent-insured-identification.ipynb
```

Versions utilisées : **Python 3.12**, pandas 3.0, numpy 2.5, scikit-learn 1.9, matplotlib 3.11,
seaborn 0.13. Toutes les graines aléatoires sont fixées (`random_state=42`) : l'exécution est
**reproductible**.

## 📁 Structure du projet

```
intelligent-insured-identification/
├── .gitattributes
├── LICENSE
├── README.md
├── data/
│   ├── dataset.csv
│   └── generate_dataset.py
├── figures/
│   ├── 01_repartition_cible.png
│   ├── 02_valeurs_manquantes.png
│   ├── 03_motifs_manquants.png
│   ├── 04_presence_par_classe.png
│   ├── 05_taux_par_categorie.png
│   ├── 06_etat_nir.png
│   ├── 07_age.png
│   ├── 08_completude_score.png
│   ├── 09_correlations.png
│   ├── 10_carte_decision.png
│   ├── 11_comparaison_cv.png
│   ├── 12_roc_pr.png
│   ├── 13_seuil.png
│   ├── 14_confusion.png
│   ├── 15_calibration.png
│   ├── 16_importances.png
│   ├── 17_gains_cumules.png
│   └── 18_apprentissage.png
├── intelligent-insured-identification.ipynb
├── model/
│   └── model.pkl
└── old/
    ├── .gitattributes
    ├── LICENSE
    ├── README.md
    ├── data/
    │   └── dataset.csv
    ├── intelligent-insured-identification.ipynb
    ├── intelligent-insured-identification.pdf
    ├── model/
    │   └── model.pkl
    └── streamlit/
        ├── app.py
        └── requirements.txt

```

`model.pkl` contient un dictionnaire :

```python
{
  "pipeline": <Pipeline sklearn ajusté>,
  "modele": "Random Forest",
  "features_numeriques": [...], "features_categorielles": [...],
  "seuil_decision": 0.55,
  "metriques_test": {...}, "version": "2.0", "date_reference": "2026-01-01",
}
```

Utilisation :

```python
import joblib
artefact = joblib.load("model.pkl")
proba = artefact["pipeline"].predict_proba(X)[:, 1]          # X = features NUM + CAT
decision = proba >= artefact["seuil_decision"]
```

## 🔄 Ce qui a été corrigé par rapport à la version initiale

| Problème identifié | Correction apportée |
|---|---|
| Dataset de **47 lignes** | 4 000 dossiers générés par un script auditable, avec cas dégradés réalistes |
| `nir`, `bin`, `nic` lus comme des **floats** (précision et clé de contrôle perdues) | lecture en **texte**, normalisation et validation (clé mod 97, longueur, mois, département) |
| Cible **déterministe** → 100 % d'accuracy sans signification | cible **probabiliste** avec bruit irréductible assumé ; comparaison à une règle experte |
| `RandomizedSearchCV` avec des combinaisons **invalides** (`liblinear` + `elasticnet`, `penalty="none"`) → échec | grilles **compatibles par construction**, `GridSearchCV` évalué en validation croisée |
| Complétude calculée **cible incluse** (`notna().sum` sur tout le DataFrame) | liste explicite de 16 champs, cible exclue, fuite documentée et quantifiée |
| `duree_activite` négative/`NaN` imputée à 0 (mélange « en cours » / « manquant ») | `contrat_en_cours`, durées nulles conservées, incohérences comptées |
| `age = 2026 - year` | âge calculé depuis une **date de référence** explicite, dates invalides signalées |
| Aucun modèle comparé malgré le README | 4 familles comparées en CV 5-fold, métriques adaptées au déséquilibre |
| Une seule métrique (accuracy) et une matrice de confusion sur 10 dossiers | accuracy, F1 macro, ROC AUC, PR AUC, Brier, calibration, seuil métier, gains cumulés |
| Aucune interprétation chiffrée | interprétation rédigée sous **chaque** figure et chaque tableau |
| Pas de gestion du déséquilibre | `class_weight` équilibré + métriques par classe |
| Pas d'analyse d'erreurs ni d'interprétabilité | permutation importance, profils des faux positifs/négatifs, courbe d'apprentissage |

## ⚠️ Limites

* **Données synthétiques** : les ordres de grandeur sont crédibles mais ne valent pas mesure sur le
  RGCU réel. Un réentraînement sur données réelles est indispensable, avec un découpage temporel
  (les dossiers anciens ne ressemblent pas aux récents).
* **Circularité partielle** : la cible est produite par une règle utilisant des signaux proches des
  variables. Le modèle généralise cette règle, il ne découvre pas un phénomène naturel.
* **Coûts métier non chiffrés** : le seuil est choisi sous contrainte de rappel, faute de coût
  unitaire (paiement indu vs contrôle).
* **Variables absentes** : historique des corrections, ancienneté du dossier, source de saisie —
  probablement les plus prédictives en production.

## 🚀 Perspectives

1. **Boucle de rétroaction** : journaliser les corrections des gestionnaires et réentraîner sur ces
   décisions, qui constituent la vraie vérité terrain.
2. **Explicabilité par dossier** : afficher les variables ayant le plus contribué à la prédiction
   (SHAP) dans l'outil de gestion, pour rendre la décision acceptable.
3. **Détection d'anomalies non supervisée** en complément, pour les défauts jamais vus.
4. **Industrialisation** : API de scoring, monitoring de dérive (part de NIR invalides, distribution
   des scores) et réentraînement périodique.

## 🔒 Propriété intellectuelle et clause de non-responsabilité

Ce projet est un travail personnel indépendant inspiré par les défis généraux du secteur.

Il ne contient aucune information, code ou donnée confidentielle provenant d'anciens employeurs.

Toutes les données utilisées sont **synthétiques** et ont été générées à des fins de démonstration
uniquement.

## 👨‍💻 Auteur

**Alex Alkhatib**

Projet réalisé suite à une réflexion menée lors d'une alternance à la CNAV, avec une volonté de
concrétiser une application réelle de l'IA.

*Licence MIT — voir [LICENSE](LICENSE).*
