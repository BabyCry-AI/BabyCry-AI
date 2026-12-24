from sklearn.dummy import DummyClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.compose import ColumnTransformer


def get_models():

    models = {

        "B0": DummyClassifier(
            strategy="most_frequent"
        ),

        "B1": make_pipeline(

            ColumnTransformer([
                (
                    "basic_features",
                    "passthrough",
                    [0, 1, 2, 3]
                )
            ]),

            StandardScaler(),

            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        ),

        "B2": make_pipeline(

            StandardScaler(),

            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        ),

        "B3": make_pipeline(

            StandardScaler(),

            SVC(
                kernel="rbf",
                C=1,
                class_weight="balanced",
                random_state=42
            )
        )
    }

    return models