import numpy as np

from sklearn.model_selection import StratifiedGroupKFold


SEED = 42


def build_groups(df):
    """
    Regroupe les fichiers appartenant au même groupe
    ou possédant le même hash SHA256.
    """

    parent = {}

    def find(x):

        if x not in parent:
            parent[x] = x

        if parent[x] != x:
            parent[x] = find(parent[x])

        return parent[x]

    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for group, sha256 in zip(
        df["group"],
        df["sha256"]
    ):

        union(
            f"group:{group}",
            f"sha256:{sha256}"
        )

    return np.array([
        find(f"group:{group}")
        for group in df["group"]
    ])


def validate_split(df, y, labels, train, val, test):

    # Vérification de la couverture des données

    indices = np.concatenate([train, val, test])

    if len(indices) != len(df):
        return False

    if len(np.unique(indices)) != len(df):
        return False

    # Vérification de la présence des classes

    for idx in [train, val, test]:

        if len(idx) == 0:
            return False

        if set(y[idx]) != labels:
            return False

    # Vérification des fuites de données

    for column in ["group", "sha256"]:

        a = set(df.iloc[train][column])
        b = set(df.iloc[val][column])
        c = set(df.iloc[test][column])

        if a & b or a & c or b & c:
            return False

    return True


def make_split(df, task):

    required_columns = [
        "label",
        "group",
        "sha256"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Colonne manquante : {column}"
            )

        if df[column].isna().any():

            raise ValueError(
                f"Valeurs manquantes : {column}"
            )

        if (df[column].astype(str).str.strip() == "").any():

            raise ValueError(
                f"Valeurs vides : {column}"
            )

    y = df["label"].to_numpy()

    labels = set(y)

    groups = build_groups(df)

    chosen = None

    # Conservation des folds existants pour la détection
    # uniquement s'ils ne contiennent aucune fuite.

    if task == "detection" and "fold" in df.columns:

        train = np.flatnonzero(
            df["fold"].isin([1, 2, 3]).to_numpy()
        )

        val = np.flatnonzero(
            (df["fold"] == 4).to_numpy()
        )

        test = np.flatnonzero(
            (df["fold"] == 5).to_numpy()
        )

        if validate_split(
            df, y, labels, train, val, test
        ):

            chosen = (train, val, test)

            print("Folds existants valides.")

        else:

            print(
                "Fuite ou répartition invalide "
                "dans les folds existants."
            )

            print(
                "Nouvelle séparation par groupes..."
            )

    # Séparation stratifiée par groupes

    if chosen is None:

        if len(np.unique(groups)) < 5:

            raise ValueError(
                "Nombre de groupes insuffisant "
                "pour créer 5 folds."
            )

        for seed in range(SEED, SEED + 100):

            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=seed
            )

            folds = [
                test_index

                for _, test_index in splitter.split(
                    df,
                    y,
                    groups
                )
            ]

            for i in range(5):

                for j in range(5):

                    if i == j:
                        continue

                    test = folds[i]
                    val = folds[j]

                    train = np.setdiff1d(
                        np.arange(len(df)),
                        np.concatenate([val, test])
                    )

                    if validate_split(
                        df,
                        y,
                        labels,
                        train,
                        val,
                        test
                    ):

                        chosen = (
                            train,
                            val,
                            test
                        )

                        break

                if chosen is not None:
                    break

            if chosen is not None:
                break

    if chosen is None:

        raise ValueError(
            "Impossible de séparer les groupes "
            "sans fuite et avec toutes les classes."
        )

    train, val, test = chosen

    # Vérification finale des classes

    for indices in [train, val, test]:

        if set(y[indices]) != labels:

            raise ValueError(
                "Classe absente d'un ensemble"
            )

    # Vérification finale des fuites

    for column in ["group", "sha256"]:

        a = set(df.iloc[train][column])
        b = set(df.iloc[val][column])
        c = set(df.iloc[test][column])

        assert not (
            a & b or a & c or b & c
        ), f"Fuite : {column}"

    # Affichage des résultats

    print("\n========== DATA SPLIT ==========")

    print(f"Task       : {task}")
    print(f"Total      : {len(df)}")
    print(f"Train      : {len(train)}")
    print(f"Validation : {len(val)}")
    print(f"Test       : {len(test)}")

    print("\nTrain labels :")

    print(df.iloc[train]["label"].value_counts())

    print("\nValidation labels :")

    print(df.iloc[val]["label"].value_counts())

    print("\nTest labels :")

    print(df.iloc[test]["label"].value_counts())

    print("\nAucune fuite de groupe.")
    print("Aucune fuite SHA256.")
    print("DATA SPLIT READY")

    return train, val, test