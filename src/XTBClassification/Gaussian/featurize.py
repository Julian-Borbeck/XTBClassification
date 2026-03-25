from XTBClassification.util.utilProcessing import read_cube_to_df, get_atom_spheres, keep_largest_fragment_with_conformer, closest_atom_to_vdw, rotate_vector_to_reference_frame
from XTBClassification.MachineLearning.shellStats import construct_tree, shell_stats_vector, shell_stats_single
from XTBClassification.util.processElement import get_voxel
from rdkit import Chem
from tqdm.auto import tqdm
import numpy as np
import pandas as pd

def create_feature_df_gaussian(ligand_config, max_energy = 10, contains_std = True):

    rows = []

    for receptor in ligand_config:

        ligands = receptor["ligands"]

        receptor_xyz = Chem.MolFromXYZFile(receptor["receptor_xyz"])
        centers_receptor, radii_receptor = get_atom_spheres(receptor_xyz, conf_id=-1, probe_radius=0, include_hs=True)

        for ligand in tqdm(ligands, desc="Processing ligands", unit="ligand"):

            sdf_files = ligand["sdf_files"]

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
                                                          
                        if(contains_std):
                            row_dict = {
                                    "file": file,
                                    "element": symbol,
                                    "std": float(std),
                                    "x": x,
                                    "y": y,
                                    "z": z,
                                    "radial_dist": distance - radius,
                                    "energy": interaction_energy,
                                    "angle_ring": angle_torsion,
                                    "angle_bond": angle_bond
                                }
                        else:
                            row_dict = {
                                    "file": file,
                                    "element": symbol,
                                    "x": x,
                                    "y": y,
                                    "z": z,
                                    "radial_dist": distance - radius,
                                    "energy": interaction_energy,
                                    "angle_ring": angle_torsion,
                                    "angle_bond": angle_bond
                                }

                        rows.append(row_dict)
                
    df = pd.DataFrame(rows)

    return df
