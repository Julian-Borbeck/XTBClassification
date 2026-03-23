import numpy as np
import pandas as pd
from rdkit import Chem
from XTBClassification.util.utilProcessing import signed_distance_to_vdw_surface

def get_voxel(df, bin_size = 80):
    nx = ny = nz = na = nb = bin_size 

    # create bin edges
    x_bins = np.linspace(df.x.min(), df.x.max(), nx)
    y_bins = np.linspace(df.y.min(), df.y.max(), ny)
    z_bins = np.linspace(df.z.min(), df.z.max(), nz)
    a_bins = np.linspace(0, 180, na)
    b_bins = np.linspace(df.iloc[:, -1].min(), df.iloc[:, -1].max(), nb)

    df["x_bin"] = np.digitize(df.x, x_bins)
    df["y_bin"] = np.digitize(df.y, y_bins)
    df["z_bin"] = np.digitize(df.z, z_bins)
    df["a_bin"] = np.digitize(df.iloc[:, -2], a_bins)
    df["b_bin"] = np.digitize(df.iloc[:, -1], b_bins)

    group_cols = ["element", "x_bin", "y_bin", "z_bin", "a_bin", "b_bin"]

    voxel = (
        df
        .groupby(group_cols)
        .mean(numeric_only=True)
        .reset_index()
    )

    voxel["x"] = x_bins[voxel.x_bin - 1]
    voxel["y"] = y_bins[voxel.y_bin - 1]
    voxel["z"] = z_bins[voxel.z_bin - 1]

    return voxel

def get_empty_voxel(elem, mol_coords, radius, radii, center, bin_xyz = 20, bin_angle = 10):

    nx = ny = nz = bin_xyz
    na = nb = bin_angle

    x_bins = np.linspace(mol_coords.x.min() - 5, mol_coords.x.max() + 5, nx)
    y_bins = np.linspace(mol_coords.y.min() - 5, mol_coords.y.max() + 5, ny)
    z_bins = np.linspace(mol_coords.z.min() - 5, mol_coords.z.max() + 5, nz)
    a_bins = np.linspace(0, 180, na)
    b_bins = np.linspace(20, 100, nb)

    X, Y, Z, A, B = np.meshgrid(
        x_bins, y_bins, z_bins, a_bins, b_bins, indexing="ij"
    )

    voxel = pd.DataFrame({
        "symbol": elem,
        "x": X.ravel(),
        "y": Y.ravel(),
        "z": Z.ravel(),
        "angle_torsion": A.ravel(),
        "angle_bond": B.ravel(),
    })

    voxel["x_bin"] = np.digitize(voxel["x"], x_bins)
    voxel["y_bin"] = np.digitize(voxel["y"], y_bins)
    voxel["z_bin"] = np.digitize(voxel["z"], z_bins)
    voxel["a_bin"] = np.digitize(voxel["angle_torsion"], a_bins)
    voxel["b_bin"] = np.digitize(voxel["angle_bond"], b_bins)

    coords = voxel[["x", "y", "z"]].to_numpy()

    radius_dist = []

    for p in coords:
        d_signed, _ = signed_distance_to_vdw_surface(center, radii, p)
        radius_dist.append(d_signed - radius)

    voxel["radius_dist"] = radius_dist

    return voxel