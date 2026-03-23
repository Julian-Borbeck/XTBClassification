from XTBClassification.util.utilLoad import load_json_and_validate
from XTBClassification.util.utilProcessing import get_atom_spheres
from XTBClassification.MachineLearning.featurize import create_feature_df
from XTBClassification.MachineLearning.modelTrain import crossval_model, fit_model
from XTBClassification.MachineLearning.modelPipeline import ml_selector, voxelize
from rdkit import Chem

receptor_xyz = Chem.MolFromXYZFile("example_assets/methanethiol.xyz")
centers_receptor, radii_receptor = get_atom_spheres(receptor_xyz, conf_id=-1, probe_radius=0, include_hs=True)

centroid = centers_receptor.mean(axis = 0)

config = load_json_and_validate("example_config.json")

feature_df = create_feature_df(config, max_energy = 10, r_min=0.3, r_max=2.0, n_radii=20, tol=0.1, contains_std = True)

voxel = voxelize(feature_df, centroid)

results, oof_df = crossval_model(voxel, predict_oof = True)

full_model = fit_model(voxel, n_estimators = 500, min_samples_split = 2, min_samples_leaf = 1)

top_indicies = ml_selector(full_model, voxel, n = 10)

print(top_indicies)