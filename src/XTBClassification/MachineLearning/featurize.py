from XTBClassification.util.utilProcessing import read_cube_to_df, get_atom_spheres, keep_largest_fragment_with_conformer, closest_atom_to_vdw, rotate_vector_to_reference_frame
from XTBClassification.MachineLearning.shellStats import construct_tree, shell_stats_vector, shell_stats_single
from XTBClassification.util.processElement import get_voxel
from rdkit import Chem
from tqdm.auto import tqdm
import numpy as np
import pandas as pd

def create_feature_df(ligand_config, max_energy = 10, r_min=0.3, r_max=2.0, n_radii=20, tol=0.1, contains_std = True):

    rows = []

    for receptor in ligand_config:

        ligands = receptor["ligands"]
        df_esp_receptor = read_cube_to_df(receptor["receptor_esp"], "esp")
        df_eldens_receptor = read_cube_to_df(receptor["receptor_eldens"], "eldens")
        df_esp_receptor["eldens"] = df_eldens_receptor["eldens"]

        receptor_xyz = Chem.MolFromXYZFile(receptor["receptor_xyz"])
        centers_receptor, radii_receptor = get_atom_spheres(receptor_xyz, conf_id=-1, probe_radius=0, include_hs=True)

        tree_receptor = construct_tree(df_esp_receptor)

        for ligand in tqdm(ligands, desc="Processing ligands", unit="ligand"):

            sdf_files = ligand["sdf_files"]
            df_esp_ligand = read_cube_to_df(ligand["ligand_esp"], "esp")
            df_eldens_ligand = read_cube_to_df(ligand["ligand_eldens"], "eldens")
            df_esp_ligand["eldens"] = df_eldens_ligand["eldens"]

            ligand_xyz = Chem.MolFromXYZFile(ligand["ligand_xyz"])
            centers_ligand, radii_ligand = get_atom_spheres(ligand_xyz, conf_id=-1, probe_radius=0, include_hs=True)

            tree_ligand = construct_tree(df_esp_ligand)

            for sdf_path in ligand["sdf_files"]:
                suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)

                for mol in suppl:
                    if(mol is None):
                        continue

                    mol2 = keep_largest_fragment_with_conformer(mol)
                    id_ = mol.GetProp("_Name")
                    file = sdf_path
                    if(contains_std):
                        if(mol.HasProp("committee_std")):
                            std = mol.GetProp("committee_std")
                        else:
                            continue

                    interaction_energy = float(mol.GetProp("interaction_energy"))

                    if(interaction_energy < max_energy):
                            
                        symbol, x, y, z, distance, radius, angle_torsion, angle_bond, closest_number, vector, coordinates = closest_atom_to_vdw(mol2, centers_receptor, radii_receptor)
                                    
                        rotated_vector, transformed_anchor = rotate_vector_to_reference_frame(coordinates, centers_ligand, vector, np.array([x, y, z]))

                        esp_mean, esp_std, eldens_mean, eldens_std =  shell_stats_single(np.array([x, y, z]), tree_receptor, r_min=r_min, r_max=r_max, n_radii=n_radii, tol=tol)       

                        feature_vector = shell_stats_vector(transformed_anchor, rotated_vector, tree_ligand)
                                    
                        row = np.concatenate([
                            esp_mean,
                            esp_std,
                            eldens_mean,
                            eldens_std,
                            feature_vector,
                            np.array([
                                distance - radius,
                                interaction_energy,
                                angle_torsion,
                                angle_bond,
                                ])
                            ])
                        if(contains_std):
                            row_dict = {
                                    "file": file,
                                    "element": symbol,
                                    "std": float(std),
                                    "x": x,
                                    "y": y,
                                    "z": z,
                                    **{f"f{i}": v for i, v in enumerate(row)}
                                }
                        else:
                            row_dict = {
                                    "file": file,
                                    "element": symbol,
                                    "x": x,
                                    "y": y,
                                    "z": z,
                                    **{f"f{i}": v for i, v in enumerate(row)}
                                }

                        rows.append(row_dict)
                
    df = pd.DataFrame(rows)

    return df
