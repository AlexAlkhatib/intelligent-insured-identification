"""
Génération du jeu de données synthétique « Intelligent Insured Identification »
=============================================================================

Ce script produit `dataset.csv`, un jeu de données **entièrement fictif** qui simule
des dossiers d'assurés issus d'un répertoire de carrière (type RGCU) :

* des dossiers complets et exploitables ;
* des dossiers partiels (données manquantes, NIR incomplet) ;
* des dossiers dégradés ou incohérents (dates impossibles, clé NIR invalide,
  numéros mal saisis, etc.).

La variable cible `identifie` n'est **pas** une simple copie d'une colonne : elle
résulte d'une règle métier probabiliste qui reproduit la décision d'un gestionnaire :

    1. un NIR valide et cohérent suffit presque toujours à identifier l'assuré ;
    2. sans NIR, un bloc d'identité complet (nom, prénom, date et lieu de naissance)
       complété par une adresse permet l'identification, mais avec une confiance
       plus faible ;
    3. un dossier sans identité exploitable est presque toujours non identifié.

Un bruit irréductible (décisions d'arbitrage humaines, homonymies, pièces
justificatives) est introduit volontairement : la performance d'un modèle ne peut
donc pas atteindre 100 %, ce qui rend l'évaluation réaliste.

Reproductibilité : `python generate_dataset.py` (graine fixée à 42).

⚠️ Aucune donnée réelle, aucune donnée confidentielle : tout est simulé.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paramètres globaux
# ---------------------------------------------------------------------------
SEED = 42
N_ROWS = 4_000
REFERENCE_DATE = pd.Timestamp("2026-01-01")  # date de "traitement" du répertoire

# Communes françaises : nom -> code département (utilisé pour valider le NIR)
CITIES: dict[str, str] = {
    "Paris": "75", "Marseille": "13", "Lyon": "69", "Toulouse": "31",
    "Nice": "06", "Nantes": "44", "Montpellier": "34", "Strasbourg": "67",
    "Bordeaux": "33", "Lille": "59", "Rennes": "35", "Reims": "51",
    "Tours": "37", "Dijon": "21", "Angers": "49", "Nimes": "30",
    "Clermont-Ferrand": "63", "Le Mans": "72", "Brest": "29", "Limoges": "87",
    "Besancon": "25", "Perpignan": "66", "Metz": "57", "Orleans": "45",
    "Rouen": "76", "Caen": "14", "Nancy": "54", "Valence": "26",
}

FOREIGN_CITIES = ["Bruxelles", "Geneve", "Casablanca", "Alger", "Tunis", "Lisbonne", "Madrid"]

LAST_NAMES = [
    "Dupont", "Martin", "Durand", "Lefevre", "Bernard", "Petit", "Robert",
    "Richard", "Moreau", "Simon", "Laurent", "Michel", "Garcia", "David",
    "Bertrand", "Roux", "Vincent", "Fournier", "Morel", "Girard", "Andre",
    "Mercier", "Blanc", "Guerin", "Boyer", "Chevalier", "Francois", "Legrand",
    "Gauthier", "Perrin", "Robin", "Clement", "Morin", "Nicolas", "Henry",
    "Roussel", "Mathieu", "Gautier", "Masson", "Marchand", "Duval", "Denis",
    "Dumont", "Marie", "Lemaire", "Noel", "Meyer", "Dufour", "Meunier", "Brun",
]

FIRST_NAMES_F = [
    "Alice", "Emma", "Chloe", "Lea", "Manon", "Camille", "Sarah", "Ines",
    "Lina", "Julie", "Sophie", "Nadia", "Fatima", "Claire", "Elodie", "Aurelie",
    "Pauline", "Margaux", "Salome", "Yasmine", "Jeanne", "Louise", "Anaelle",
    "Charlotte", "Mathilde", "Amelie", "Celine", "Laura", "Nora", "Zoe",
]

FIRST_NAMES_M = [
    "Bob", "Charlie", "Lucas", "Hugo", "Theo", "Nathan", "Louis", "Gabriel",
    "Adam", "Rayan", "Mehdi", "Karim", "Julien", "Thomas", "Antoine", "Pierre",
    "Nicolas", "Alexandre", "Maxime", "Etienne", "Bastien", "Clement", "Yanis",
    "Sofiane", "Ibrahim", "Marc", "Paul", "Vincent", "Damien", "Olivier",
]

STREETS = [
    "rue Victor Hugo", "avenue de la Republique", "rue Nationale",
    "rue Sainte-Catherine", "boulevard Voltaire", "rue des Lilas",
    "place de la Mairie", "allee des Peupliers", "chemin du Moulin",
    "rue Jean Jaures", "avenue du General de Gaulle", "rue Pasteur",
    "rue Emile Zola", "impasse des Acacias", "quai de la Loire",
]

EMPLOYERS = [
    "Carrefour", "Total", "Amazon", "Danone", "SNCF", "EDF", "Orange",
    "Renault", "Airbus", "BNP Paribas", "La Poste", "Veolia", "Sanofi",
    "Michelin", "Capgemini", "Decathlon", "Accor", "Engie", "Sodexo",
    "Independant", "Freelance", "Boulangerie Martin", "Cabinet Infirmier Leroy",
]

# Régime d'affiliation -> organismes plausibles
REGIME_ORGANISMES = {
    "General": ["CPAM", "CARSAT"],
    "Agricole": ["MSA"],
    "Independant": ["RSI", "SSI"],
    "Fonctionnaire": ["CNAV", "CPAM"],
}

PROFILE_PROBS = {"complet": 0.50, "partiel": 0.32, "degrade": 0.18}

# Proximité ville de naissance / commune de résidence (mobilité résidentielle)
MOBILITY_RATE = 0.28


# ---------------------------------------------------------------------------
# Fonctions utilitaires
# ---------------------------------------------------------------------------
def nir_key(nir13: str) -> str:
    """Clé de contrôle du NIR : 97 - (numéro à 13 chiffres mod 97)."""
    return f"{97 - int(nir13) % 97:02d}"


def build_nir(sexe: str, ddn: pd.Timestamp, dept: str, rng: np.random.Generator) -> str:
    """Construit un NIR à 15 chiffres valide (clé de contrôle correcte)."""
    sex_digit = 1 if sexe == "M" else 2
    commune = rng.integers(1, 990)
    ordre = rng.integers(1, 990)
    base13 = f"{sex_digit}{ddn.year % 100:02d}{ddn.month:02d}{dept}{commune:03d}{ordre:03d}"
    return base13 + nir_key(base13)


def corrupt_nir(nir: str, rng: np.random.Generator) -> str:
    """Dégrade un NIR valide pour simuler une saisie de mauvaise qualité."""
    kind = rng.choice(
        ["tronque", "cle_invalide", "masque", "espaces", "mois_invalide"],
        p=[0.30, 0.30, 0.14, 0.13, 0.13],
    )
    if kind == "tronque":
        return nir[: rng.integers(8, 14)]
    if kind == "cle_invalide":
        wrong = (int(nir[13:]) + rng.integers(1, 98)) % 100
        return nir[:13] + f"{wrong:02d}"
    if kind == "masque":
        start = int(rng.integers(2, 9))
        return nir[:start] + "X" * 5 + nir[start + 5:]
    if kind == "espaces":
        return f"{nir[:1]} {nir[1:3]} {nir[3:5]} {nir[5:7]} {nir[7:10]} {nir[10:13]} {nir[13:]}"
    # mois invalide (00 ou 13) : le numéro est structurellement impossible
    month = rng.choice(["00", "13"])
    return nir[:3] + month + nir[5:13] + nir[13:]


def fmt_date(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None or pd.isna(ts) else ts.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Génération
# ---------------------------------------------------------------------------
def generate(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profiles = rng.choice(
        list(PROFILE_PROBS), size=n_rows, p=list(PROFILE_PROBS.values())
    )
    rows: list[dict] = []

    for profile in profiles:
        # ------------------------------------------------------------------
        # 1. Vérité terrain : identité et carrière
        # ------------------------------------------------------------------
        sexe = str(rng.choice(["M", "F"], p=[0.49, 0.51]))
        nom = str(rng.choice(LAST_NAMES))
        prenom = str(rng.choice(FIRST_NAMES_M if sexe == "M" else FIRST_NAMES_F))

        age = int(np.clip(rng.normal(46, 15), 18, 95))
        ddn = REFERENCE_DATE - pd.Timedelta(days=int(age * 365.25 + rng.integers(0, 365)))

        etranger = rng.random() < 0.07
        if etranger:
            pays = str(rng.choice([c for c in ["Belgique", "Suisse", "Maroc", "Algerie", "Tunisie", "Portugal", "Espagne"]]))
            lieu = str(rng.choice(FOREIGN_CITIES))
            dept_naissance = "99"  # né à l'étranger : département 99 dans le NIR
        else:
            pays = "France"
            lieu = str(rng.choice(list(CITIES)))
            dept_naissance = CITIES[lieu]

        # Commune de résidence : souvent la ville de naissance, sinon mobilité
        if rng.random() < MOBILITY_RATE:
            commune = str(rng.choice([c for c in CITIES if c != lieu]))
        else:
            commune = lieu if not etranger else str(rng.choice(list(CITIES)))

        adresse = f"{int(rng.integers(1, 120))} {rng.choice(STREETS)}"

        regime = str(rng.choice(list(REGIME_ORGANISMES), p=[0.62, 0.10, 0.18, 0.10]))
        organisme = str(rng.choice(REGIME_ORGANISMES[regime]))
        employeur = str(rng.choice(EMPLOYERS))

        debut_year = int(np.clip(ddn.year + rng.normal(22, 4), ddn.year + 16, 2025))
        date_debut = pd.Timestamp(year=min(debut_year, 2024), month=int(rng.integers(1, 13)), day=1)
        en_cours = rng.random() < 0.30
        if en_cours:
            date_fin = None
        else:
            duree_jours = int(rng.integers(90, 20 * 365))
            date_fin = date_debut + pd.Timedelta(days=duree_jours)

        bin_ = f"{int(rng.integers(1000, 99999)):05d}"
        nic = f"{int(rng.integers(1, 999)):03d}"

        # ------------------------------------------------------------------
        # 2. NIR : valide ou dégradé selon le profil du dossier
        # ------------------------------------------------------------------
        p_nir_present = {"complet": 0.98, "partiel": 0.75, "degrade": 0.45}[profile]
        p_nir_valide = {"complet": 0.93, "partiel": 0.55, "degrade": 0.25}[profile]

        nir: str | None
        if rng.random() < p_nir_present:
            nir = build_nir(sexe, ddn, dept_naissance, rng)
            if rng.random() > p_nir_valide:
                nir = corrupt_nir(nir, rng)
        else:
            nir = None

        # ------------------------------------------------------------------
        # 3. Valeurs manquantes (profil + mécanisme MAR léger)
        # ------------------------------------------------------------------
        p_missing = {
            "complet": dict(critical=0.01, adresse=0.03, commune=0.02, carrier=0.05, dates=0.04),
            "partiel": dict(critical=0.12, adresse=0.28, commune=0.16, carrier=0.34, dates=0.12),
            "degrade": dict(critical=0.48, adresse=0.62, commune=0.45, carrier=0.68, dates=0.38),
        }[profile]

        record = {
            "nom": nom, "prenom": prenom, "sexe": sexe,
            "date_naissance": fmt_date(ddn),
            "lieu_naissance": lieu, "adresse": adresse, "commune": commune,
            "pays": pays, "nir": nir, "organisme": organisme,
            "employeur": employeur, "bin": bin_, "nic": nic,
            "date_debut": fmt_date(date_debut), "date_fin": fmt_date(date_fin),
            "regime": regime,
        }

        # Bloc identité totalement absent (dossier "coquille vide") : 8 % des dégradés
        if profile == "degrade" and rng.random() < 0.08:
            for col in ["nom", "prenom", "date_naissance", "lieu_naissance", "adresse", "commune"]:
                record[col] = None
        else:
            for col in ["nom", "prenom", "date_naissance", "lieu_naissance", "sexe"]:
                if rng.random() < p_missing["critical"] * (0.4 if col == "sexe" else 1.0):
                    record[col] = None
            if rng.random() < p_missing["adresse"]:
                record["adresse"] = None
            if rng.random() < p_missing["commune"]:
                record["commune"] = None
            # MAR : les indépendants renseignent moins souvent l'adresse
            if regime == "Independant" and rng.random() < 0.15:
                record["adresse"] = None
            for col in ["organisme", "employeur", "bin", "nic"]:
                if rng.random() < p_missing["carrier"]:
                    record[col] = None
            for col in ["date_debut", "date_fin"]:
                if rng.random() < p_missing["dates"]:
                    record[col] = None
            if rng.random() < 0.04:  # pays manquant
                record["pays"] = None
            if rng.random() < 0.05:  # régime manquant (information d'affiliation)
                record["regime"] = None

        # ------------------------------------------------------------------
        # 4. Incohérences et formats dégradés
        # ------------------------------------------------------------------
        # dates de naissance saisies dans un format non ISO
        if record["date_naissance"] and rng.random() < 0.02:
            record["date_naissance"] = str(
                rng.choice(["31/02/1985", "2020-13-45", "inconnu", "0000-00-00"])
            )
        # dates de carrière dans un format non ISO
        if record["date_fin"] and rng.random() < 0.03:
            record["date_fin"] = str(rng.choice(["2020-13-01", "fin de contrat", "0000-00-00"]))
        # contrat qui se termine avant de commencer (incohérence de carrière)
        if record["date_fin"] and record["date_debut"] and rng.random() < 0.03:
            fin_valide = pd.to_datetime(record["date_fin"], errors="coerce")
            if pd.notna(fin_valide):
                record["date_debut"] = fmt_date(fin_valide + pd.Timedelta(days=180))
        # identifiants d'établissement non numériques
        if record["bin"] and rng.random() < 0.02:
            record["bin"] = str(rng.choice(["12A45", "ABCDE", "000"]))
        if record["nic"] and rng.random() < 0.02:
            record["nic"] = str(rng.choice(["A12", "9999", "1"]))
        # date de naissance dans le futur (saisie erronée)
        if record["date_naissance"] and rng.random() < 0.004:
            record["date_naissance"] = fmt_date(REFERENCE_DATE + pd.Timedelta(days=400))

        # ------------------------------------------------------------------
        # 5. Étiquette métier : règle probabiliste + bruit irréductible
        # ------------------------------------------------------------------
        nir_ok, identite_ok, adresse_ok, ddn_ok, incoherence = _signals(record)

        if not ddn_ok:
            p_identifie = 0.0  # dossier impossible : sans date de naissance valide
        elif nir_ok:
            p_identifie = 0.965
        elif incoherence:
            p_identifie = 0.10 if not identite_ok else 0.45
        elif identite_ok and adresse_ok:
            p_identifie = 0.80 if record["nir"] is None else 0.72
        elif identite_ok:
            p_identifie = 0.50 if record["nir"] is None else 0.40
        elif adresse_ok:
            p_identifie = 0.22
        else:
            p_identifie = 0.05

        record["identifie"] = int(rng.random() < p_identifie)
        rows.append(record)

    return pd.DataFrame(rows)


def _signals(record: dict) -> tuple[bool, bool, bool, bool, bool]:
    """Signaux observables utilisés par la règle métier (mirroir de l'EDA).

    Retourne (nir_ok, identite_ok, adresse_ok, date_naissance_ok, incoherence).
    """
    def present(value: object) -> bool:
        return value is not None and not (isinstance(value, float) and pd.isna(value)) and str(value).strip() != ""

    # --- NIR : structure + clé de contrôle + cohérence du département
    nir_ok = False
    raw = record.get("nir")
    if present(raw):
        digits = "".join(ch for ch in str(raw) if ch.isdigit())
        if len(str(raw).replace(" ", "")) == 15 and len(digits) == 15 and "X" not in str(raw):
            mois = int(digits[3:5]) if digits[3:5].isdigit() else 0
            cle_ok = nir_key(digits[:13]) == digits[13:]
            dept_nir = digits[5:7]
            lieu = record.get("lieu_naissance")
            pays = record.get("pays")
            if present(lieu):
                coherent = (dept_nir == CITIES.get(str(lieu)))
                if not coherent and dept_nir == "99":
                    coherent = pays not in (None, "France")
            else:
                coherent = True  # rien ne contredit le numéro
            nir_ok = bool(cle_ok and 1 <= mois <= 12 and coherent)

    # --- Bloc identité : nom, prénom, sexe, date et lieu de naissance
    ddn = pd.to_datetime(record.get("date_naissance"), errors="coerce")
    ddn_ok = bool(pd.notna(ddn) and ddn <= REFERENCE_DATE and ddn.year >= 1900)
    identite_ok = bool(
        ddn_ok
        and present(record.get("nom"))
        and present(record.get("prenom"))
        and (present(record.get("sexe")) or present(record.get("lieu_naissance")))
    )
    adresse_ok = bool(present(record.get("adresse")) and present(record.get("commune")))

    # --- Incohérence de carrière : contrat qui finit avant de commencer
    debut = pd.to_datetime(record.get("date_debut"), errors="coerce", format="%Y-%m-%d")
    fin = pd.to_datetime(record.get("date_fin"), errors="coerce", format="%Y-%m-%d")
    incoherence = bool(pd.notna(debut) and pd.notna(fin) and fin < debut)

    return nir_ok, identite_ok, adresse_ok, ddn_ok, incoherence


if __name__ == "__main__":
    df = generate()
    df.to_csv("dataset.csv", index=False)
    print(f"dataset.csv écrit : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print(f"Taux d'identification : {df['identifie'].mean():.1%}")
    print(df.head().to_string())
