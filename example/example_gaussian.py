from XTBClassification.util.utilLoad import load_json_and_validate
from XTBClassification.MachineLearning.modelPipeline import voxelize
from XTBClassification.Gaussian.featurize import create_feature_df_gaussian
from XTBClassification.Gaussian.naiveBayesGaussian import fit_gaussian_elements, print_gaussian_params
from XTBClassification.Gaussian.naiveBayesClassifier import gaussian_selector
from XTBClassification.util.utilProcessing import get_atom_spheres
from rdkit import Chem
features = ["radial_dist", "angle_ring", "angle_bond"] # features to compute the normal distributions for

receptor_xyz = Chem.MolFromXYZFile("example_assets/methanethiol.xyz")
centers_receptor, radii_receptor = get_atom_spheres(receptor_xyz, conf_id=-1, probe_radius=0, include_hs=True)

centroid = centers_receptor.mean(axis = 0)

config = load_json_and_validate("example_config_gaussian.json", isMlSchema = False)

feature_df = create_feature_df_gaussian(config, max_energy = 10, contains_std = True)

voxel = voxelize(feature_df, centroid)

parameters = fit_gaussian_elements(voxel, features, label_col = "label", element_col = "element")

print_gaussian_params(parameters)

top_indicies = gaussian_selector(voxel, parameters, features, element = "H", element_col = "element", n = 10)

print(top_indicies)