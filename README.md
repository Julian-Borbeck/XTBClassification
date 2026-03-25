# XTBClassification
A package to train models to predict uncertainty of machine learning models in the prediction of the interaction of (halogenated) compounds with receptor molecules in QM simulations.
This package contains two orthogonal approaches. A simple distance between VDW surfaces and molecule normal vectors based gaussian classifier (WIP), aswell as a machine learning based pipeline to learn uncertainty based on features derived from electron density and electrostatic potential grids. 

# Requirements
This package requires numpy,pandas,jsonschema,tqdm,scikit-learn and rdkit aswell as python>= 3.11

# Data assumptions
This package assumes that you have data on the position of your ligands around the receptor. You need to supply the following files inside of a json schema:

- Receptor xyz coordinates
- Receptor ESP and eldens grid in cube format (in Angstrom)
- Ligand xyz coordinates
- Ligand ESP and eldens grid in cube format (in Angstrom)
- a list of SDF files containing sampled positions of the ligands in relation to the receptor. The receptor needs to be at the same position in the same orientation as in the coordinate file

This data needs to be supplied to the package in the form of a json config file of the following shape:

```
[
  {
    "receptor_xyz": "...",
    "receptor_esp": "...",
    "receptor_eldens": "...",
    "ligands": [
      {
        "ligand_xyz": "...",
        "ligand_esp": "...",
        "ligand_eldens": "...",
        "sdf_files": ["...", "..."]
      }
    ]
  }
]
```

Alternatively, the esp and eldens files aswell as the ligand_xyz file are not needed if working with the Naive Bayes Gaussian Classifier. In this case `isMlSchema = False` needs to be passed to `load_json_and_validate`.

A usage example can be found in the folder `/example`, along with an example config.json

## Modelling and Features
This package works off of the following modelling approaches:

To simplify the task from a regression into a classification problem, uncertainty is threshholded under an assumption of a normal distribution. A threshhold of 3 * the standard deviation is applied, with samples above labeled as uncertain.
For the machine learning modelling, we derive a set of SE(3) invariant features. This includes simple descriptors, such as the angle of the benzene ring to the receptor surface, the angle of the closest atom and its neighbor (usually either halogen - carbon or carbon - hydrogen) to the surface of the receptor, the distance between surface of the receptor and the closest ligand atoms VWD surface, a computed QM interaction energy, which needs to be supplied in the SDF files along with the uncertainty, aswell as a set of radially aggregated descriptors for the electrostatic potential and the electron density of ligand and receptor.

These radial features are derived by taking a set of radii around a point, aggregating all points on these radii (within a tolerance t around the radius), and reporting the sum and standard deviation. This is sampled once per ligand for the receptor from the centroid of the closest ligand atom, aswell as n times for the ligand along the vector from closest ligand atom to the VDW surface. 

## Naive Bayes Gaussian Classifier
 In preliminary tests, it was shown that for our test system methanethiol, a lot of the uncertainty could be explained by overlaps in the VWD radii of receptor and ligand. Due to this, we expose a simple baseline model, a Naive Bayes Gaussian Classifier, which assumes that most of the error is distributed around this boundary, optionally in combination with the angle of the benzene ring to the surface and the angle of the closest ligand atom, its closest atom (which is usually a carbon if the atom is a halogen or a hydrogen/carbon if the atom is a carbon/hydrogen) to the surface. For each feature, the class-conditional distribution is assumed to be Gaussian

 Let $X = (x_0, x_1, ..., x_i) $ be our feature vector, $y \in \{0,1\}$ be the label 

 We compute a log odds score of 
 
 $log \frac{P(y = 1 | X)}{P(y = 0 | X)}$

 As 

 $P(y = c | X) \propto P(X | y = c) \cdot P(y = c)$ (Bayes Theorem)

 We can write:

 $log \frac{P(y = 1 | X)}{P(y = 0 | X)} = log(\frac{P(X | y = 1)}{P(X | y = 0)}) + log(\frac{P(y = 1)}{P(y = 0)})$

 We approximate under the assumption of a normal distribution per label:

 $x_i∣y =  c \sim \mathcal{N}(\mu_{i,c},\,\sigma_{i,c}^{2})\ $

 Under the assumption of independence of the features $X = (x_0, x_1, ..., x_i)$ we therefore get the Naive Bayes score as:

 $s(X) = log(\frac{P(y = 1)}{P(y = 0)}) + \sum_{x_i \in X} log(\frac{P(x_i | y = 1)}{P(x_i | y = 0)})$

For the prediction of new labels, the function `gaussian_selector` can be used. This function takes as parameter either a predicted log odds threshhold above which the indices of samples should be returned, or a number of samples for which the indices of the top scoring predicted samples should be returned. The rest of the pipeline is as explained in the following section, with the difference being that `create_feature_df_gaussian` is used instead.
Parameters can be estimated for all selected features, which should be passed as a list of column names as string, using `fit_gaussian_elements`.

## Machine Learning Pipeline
The common way to predict uncertainty with this model is the following pipeline. First, a config.json file is created as outlined above.
This file can be loaded via `load_json_and_validate`. The resulting config file can be used to generate a dataset of features in a pandas dataframe via `create_feature_df`. For this, the aggregation parameters, aswell as a maximum energy threshhold need to be specified.
To reduce data size, the data is then binned into voxels, both in 3d space aswell as in angle space for the two angle descriptors as outlined above via `voxelize`.

The resulting dataframe can be used to train and evaluate a random forest machine learning model via `crossval_model` and `fit_model` respectively. Additionally, the model can be tested for overfitting via `crossval_model_y_random`, which applies y randomization to the labels.

This pipeline was designed to enable the prediction of new molecules, optionally on new receptors. For this the function `create_feature_df` should be called with `contains_std` set to `False`. For the prediction of new labels, the function `ml_selector` can be used. This function takes as parameter either a predicted probability threshhold above which the indices of samples should be returned, or a number of samples for which the indices of the top scoring predicted probability samples should be returned.

## Quickstart
see examples/example_script.py and examples/example_gaussian.py

## Installation
First clone the repository from GitHub:
```
git clone https://github.com/Julian-Borbeck/XTBClassification.git
cd XTBClassification
```
Install dependencies and package:
```
pip install -e .
```