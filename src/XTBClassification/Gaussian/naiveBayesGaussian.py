import pandas as pd
import numpy as np
from scipy.stats import norm

def fit_gaussian(df, features, label_col, eps=1e-6):
    params = {}

    for feature in features:
        params[feature] = {}
        
        for cls in [0, 1]:
            x = df.loc[df[label_col] == cls, feature].dropna().values
            mu = x.mean()
            sigma = x.std(ddof=1)
            sigma = max(sigma, eps)
            
            params[feature][cls] = {
                "mu": mu,
                "sigma": sigma
                }
    # priors
    p1 = (df[label_col] == 1).mean()
    p0 = 1 - p1

    priors = {
        0: max(p0, eps),
        1: max(p1, eps)
    }
    
    return params, priors

def fit_gaussian_elements(df, features, label_col, element_col, eps = 1e-6, ):

    element_params = {}

    for element in df[element_col].unique():
        element_df = df[df[element_col] == element]

        params, priors = fit_gaussian(element_df, features, label_col, eps = 1e-6)

        element_params[element] = {"params": params, "priors": priors}

    return element_params

def compute_scores(df, params, priors, features):
    out = df.copy()

    for feature in features:
        mu1 = params[feature][1]["mu"]
        sigma1 = params[feature][1]["sigma"]
        mu0 = params[feature][0]["mu"]
        sigma0 = params[feature][0]["sigma"]

        out[f"{feature}_score"] = (
            norm.logpdf(out[feature], loc=mu1, scale=sigma1)
            - norm.logpdf(out[feature], loc=mu0, scale=sigma0)
        )

    out["combined_score"] = out[[f"{f}_score" for f in features]].sum(axis=1)
    out["combined_score"] += np.log(priors[1]) - np.log(priors[0])
    out["pred_proba"] = 1 / (1 + np.exp(-out["combined_score"]))

    return out

def print_gaussian_params(element_params, precision=3):
    def fmt(x):
        return f"{x:.{precision}f}"

    for element, content in element_params.items():
        print(f"\n=== Element: {element} ===")
        
        params = content["params"]
        priors = content["priors"]

        print("  Priors:")
        for cls, p in priors.items():
            print(f"    Class {cls}: {fmt(p)}")

        print("  Features:")
        for feature, cls_dict in params.items():
            print(f"    {feature}:")
            for cls, stats in cls_dict.items():
                mu = fmt(stats["mu"])
                sigma = fmt(stats["sigma"])
                print(f"      Class {cls}: μ = {mu}, σ = {sigma}")