import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, make_scorer
from XTBClassification.util.utilScoring import enrichment_scorer
from XTBClassification.util.processElement import get_voxel
from XTBClassification.util.utilProcessing import add_spherical_angles, add_sector_ids

target_col = "label"
group_col = "sector_id"
std_col = "std"
x_bin = "x_bin"
y_bin = "y_bin"
z_bin = "z_bin"
a_bin = "a_bin"
b_bin = "b_bin"
theta = "theta"
phi = "phi"
radius = "r"
phi_bin = "phi_bin"
theta_bin = "theta_bin"
x_col ="x"
y_col = "y"
z_col = "z"

exclude_cols = [x_col, y_col, z_col, target_col, group_col, std_col, x_bin, y_bin, z_bin, b_bin, radius, theta, phi,phi_bin, theta_bin]

def model_pipeline(df, n_splits = 5, n_estimators = 500, min_samples_split = 2, min_samples_leaf = 1, predict_oof = False):

    y = df[target_col]

    groups = df[group_col]
    X = df.drop(columns=exclude_cols)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        class_weight="balanced",   # useful if classes are imbalanced
        random_state=111,
        n_jobs=-1,
    )

    cv = GroupKFold(n_splits=n_splits)

    enrichment_metric = make_scorer(
        enrichment_scorer,
        response_method="predict_proba"
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "enrichment_5": enrichment_metric
    }

    cv_results = cross_validate(
        clf,
        X,
        y,
        cv=cv,
        groups=groups,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )

    results_df = pd.DataFrame(cv_results)

    if(predict_oof):
        # Out-of-fold predicted probabilities
        oof_proba = cross_val_predict(
            clf,
            X,
            y,
            cv=cv,
            groups=groups,
            method="predict_proba",
            n_jobs=-1
        )

        # For binary classification: probability of positive class
        oof_pred = (oof_proba[:, 1] >= 0.1).astype(int)

        oof_df = df.copy()
        oof_df["oof_pred"] = oof_pred
        oof_df["oof_proba"] = oof_proba[:, 1]

        return results_df, oof_df
    else:
        return results_df

def train_full_model(df, n_estimators = 500, min_samples_split = 2, min_samples_leaf = 1):

    y = df[target_col]
    X = df.drop(columns=exclude_cols)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        class_weight="balanced",   # useful if classes are imbalanced
        random_state=111,
        n_jobs=-1,
    )

    clf.fit(X, y)

    importances = clf.feature_importances_
    feature_names = X.columns.tolist()
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    return clf, imp_df

def ml_selector(model, df, n=None, threshold=None, positive_class=1):

    probs = ml_probability(model, df, positive_class)

    if n is not None:
        if n > len(probs):
            raise ValueError("n cannot be larger than number of samples")
        return np.argpartition(probs, -n)[-n:]

    if threshold is not None:
        return np.where(probs > threshold)[0]

    raise ValueError("Either n or threshold need to be set")

def ml_probability(model, df, positive_class=1):

    dataset = df.copy(deep=True)
    del dataset[dataset.columns[0]]

    if("std" not in dataset.columns):
        exclude_cols_proba = [x_col, y_col, z_col, target_col, group_col, x_bin, y_bin, z_bin, b_bin, radius, theta, phi,phi_bin, theta_bin]
    else:
        exclude_cols_proba = exclude_cols

    X = dataset.drop(columns=exclude_cols)

    probs = model.predict_proba(X)[:, positive_class]

    return probs

def voxelize(df_dataset, centroid):

    df_voxel = get_voxel(df_dataset)

    three_sigma = 3* df_voxel["std"].std()
    df_voxel["label"] = df_voxel["std"] > three_sigma
    df_voxel["label"] = df_voxel["label"].astype(int)

    df_voxel = add_spherical_angles(df_voxel, centroid)
    df_voxel = add_sector_ids(df_voxel)

    return df_voxel