import pandas as pd
from XTBClassification.MachineLearning.modelPipeline import model_pipeline, train_full_model
from joblib import dump, load
import numpy as np

def fit_model(df, n_estimators = 500, min_samples_split = 2, min_samples_leaf = 1):

    dataset = df.copy(deep=True)
    del dataset[dataset.columns[0]]

    dataset = dataset.dropna()

    full_model, importance = train_full_model(dataset)

    return full_model

def crossval_model(df, predict_oof):

    dataset = df.copy(deep=True)
    del dataset[dataset.columns[0]]

    dataset = dataset.dropna()

    if(predict_oof):
        results, oof_df = model_pipeline(dataset, predict_oof = True)
    else:
        results = model_pipeline(dataset, predict_oof = False)
        oof_df = None

    return results, oof_df

def crossval_model_y_random(df):

    dataset = df.copy(deep=True)
    del dataset[dataset.columns[0]]

    dataset = dataset.dropna()

    dataset["label"] = np.random.permutation(dataset["label"].values)


    if(predict_oof):
        results, oof_df = model_pipeline(dataset, predict_oof = True)
    else:
        results = model_pipeline(dataset, predict_oof = False)
        oof_df = None

    return results, oof_df

