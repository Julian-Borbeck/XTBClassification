import numpy as np
from XTBClassification.Gaussian.naiveBayesGaussian import compute_scores

def gaussian_ranker(df, params, features, element, element_col):
    
    params_element = params[element]["params"]
    priors_element = params[element]["priors"]

    element_df = df[df[element_col] == element]

    return compute_scores(element_df, params_element, priors_element, features)

def gaussian_selector(df, params, features, element, element_col, n = None, threshhold = None):

    ranking_df = gaussian_ranker(df, params, features, element, element_col)

    if(n is not None):
        return ranking_df["pred_proba"].nlargest(n).index.tolist()

    if(threshhold is not None):
        return ranking_df.index[ranking_df["pred_proba"] > threshold].tolist()
    
    else:
        raise ValueError('Either n or threshhold need to be set')