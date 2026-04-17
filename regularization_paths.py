import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/telecom_churn.csv")

target_col = "churned"

X = df.drop(columns=[target_col])
y = df[target_col]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
    ]
)
C_values = np.logspace(-3, 2, 20)
print(C_values)
def get_coefficient_paths(X_train, y_train, preprocessor, C_values, penalty):
    coef_list = []
    feature_names = None

    for C in C_values:
        solver = "liblinear" if penalty == "l1" else "lbfgs"

        model = Pipeline([
            ("preprocess", preprocessor),
            ("logreg", LogisticRegression(
                penalty=penalty,
                C=C,
                solver=solver,
                max_iter=5000,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)

        if feature_names is None:
            feature_names = model.named_steps["preprocess"].get_feature_names_out()

        coefs = model.named_steps["logreg"].coef_[0]
        coef_list.append(coefs)

    coef_df = pd.DataFrame(coef_list, columns=feature_names)
    coef_df["C"] = C_values
    return coef_df

l1_paths = get_coefficient_paths(X_train, y_train, preprocessor, C_values, penalty="l1")
l2_paths = get_coefficient_paths(X_train, y_train, preprocessor, C_values, penalty="l2")

print(l1_paths.head())
print(l2_paths.head())
import matplotlib.pyplot as plt

def first_zeroed_features(l1_paths, tol=1e-6):
    feature_cols = [col for col in l1_paths.columns if col != "C"]
    zero_info = []

    for feature in feature_cols:
        zero_mask = abs(l1_paths[feature]) <= tol
        if zero_mask.any():
            first_zero_C = l1_paths.loc[zero_mask, "C"].min()
            zero_info.append((feature, first_zero_C))

    zero_df = pd.DataFrame(zero_info, columns=["feature", "first_zero_C"])
    return zero_df.sort_values("first_zero_C")

def plot_paths_with_annotations(l1_paths, l2_paths, zeroed_df, top_n=12, annotate_n=5):
    feature_cols = [col for col in l1_paths.columns if col != "C"]

    max_abs = {}
    for feature in feature_cols:
        max_abs[feature] = max(
            abs(l1_paths[feature]).max(),
            abs(l2_paths[feature]).max()
        )

    top_features = sorted(max_abs, key=max_abs.get, reverse=True)[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for feature in feature_cols:
        alpha = 1.0 if feature in top_features else 0.2
        lw = 2 if feature in top_features else 1

        axes[0].plot(l1_paths["C"], l1_paths[feature], alpha=alpha, linewidth=lw)
        axes[1].plot(l2_paths["C"], l2_paths[feature], alpha=alpha, linewidth=lw)

    axes[0].set_xscale("log")
    axes[1].set_xscale("log")

    axes[0].set_title("L1 Regularization Path")
    axes[1].set_title("L2 Regularization Path")

    axes[0].set_xlabel("C (log scale)")
    axes[1].set_xlabel("C (log scale)")
    axes[0].set_ylabel("Coefficient Value")

    axes[0].axhline(0, linestyle="--")

    for _, row in zeroed_df.head(5).iterrows():
        feature = row["feature"]
        zero_C = row["first_zero_C"]
        y_val = l1_paths.loc[l1_paths["C"] == zero_C, feature].iloc[0]

        axes[0].annotate(feature, (zero_C, y_val), fontsize=8)

        plt.tight_layout()
        plt.savefig("regularization_path.png")
        plt.show()

zeroed_df = first_zeroed_features(l1_paths)

print(zeroed_df.head())
plot_paths_with_annotations(l1_paths, l2_paths, zeroed_df)