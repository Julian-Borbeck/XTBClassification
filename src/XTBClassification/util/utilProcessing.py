import numpy as np
import pandas as pd
from rdkit import Chem
import random

VDW_RADII = {
    1: 1.20,  # H
    6: 1.70,  # C
    8: 1.58, # O
    16: 1.80, # S
    17: 1.75, # Cl
    35: 1.85, # Br
    53: 1.98, # I
}

def signed_distance_to_vdw_surface(centers, radii, point_xyz):

    p = np.asarray(point_xyz, dtype=float).reshape(1, 3)


    d_center = np.linalg.norm(centers - p, axis=1)
    d_spheres = d_center - radii

    idx = np.argmin(d_spheres)
    direction = point_xyz - centers[idx]
    direction /= np.linalg.norm(direction)
    
    return float(d_spheres.min()), direction

def read_cube_to_df(path, value_col = "esp"):

    with open(path, "r") as f:
        f.readline()
        f.readline()

        parts = f.readline().split()
        natoms = int(parts[0])
        origin = np.array(list(map(float, parts[1:4])), dtype=float)

        n1, *v1 = f.readline().split()
        n2, *v2 = f.readline().split()
        n3, *v3 = f.readline().split()

        n1, n2, n3 = int(n1), int(n2), int(n3)
        v1 = np.array(list(map(float, v1)), dtype=float)
        v2 = np.array(list(map(float, v2)), dtype=float)
        v3 = np.array(list(map(float, v3)), dtype=float)

        for _ in range(abs(natoms)):
            f.readline()

        data = np.fromstring(f.read(), sep=" ", dtype=float)

    expected = n1 * n2 * n3
    if data.size < expected:
        raise ValueError(f"Not enough grid values: got {data.size}, expected {expected}")
    if data.size > expected:
        data = data[:expected]

    grid = data.reshape((n1, n2, n3), order="C")

    i = np.arange(n1, dtype=float)[:, None, None]
    j = np.arange(n2, dtype=float)[None, :, None]
    k = np.arange(n3, dtype=float)[None, None, :]

    coords = (origin[None, None, None, :]
              + i[..., None] * v1[None, None, None, :]
              + j[..., None] * v2[None, None, None, :]
              + k[..., None] * v3[None, None, None, :])

    xyz = coords.reshape(-1, 3)
    vals = grid.reshape(-1)

    df = pd.DataFrame({
        "x": xyz[:, 0],
        "y": xyz[:, 1],
        "z": xyz[:, 2],
        value_col: vals
    })
    return df

def get_atom_spheres(mol, conf_id=-1, probe_radius=0.0, include_hs=True):
    if mol.GetNumConformers() == 0:
        raise ValueError("Molecule has no conformers/3D coordinates.")

    conf = mol.GetConformer(conf_id)
    centers = []
    radii = []

    for a in mol.GetAtoms():
        if (not include_hs) and a.GetAtomicNum() == 1:
            continue
        z = a.GetAtomicNum()
        if z not in VDW_RADII:
            raise KeyError(f"No VdW radius for atomic number {z} ({a.GetSymbol()}). Add it to VDW_RADII.")

        p = conf.GetAtomPosition(a.GetIdx())
        centers.append([p.x, p.y, p.z])
        radii.append(VDW_RADII[z] + probe_radius)

    return np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)

def keep_largest_fragment_with_conformer(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        raise Exception("No two fragments")

    frag = max(frags, key=lambda m: m.GetNumAtoms())
    return frag

def signed_distance_to_vdw_surface(centers, radii, point_xyz):

    p = np.asarray(point_xyz, dtype=float).reshape(1, 3)

    # distances to atom centers
    d_center = np.linalg.norm(centers - p, axis=1)
    # signed distances to each sphere surface
    d_spheres = d_center - radii
    # closest surface among spheres

    idx = np.argmin(d_spheres)
    direction = point_xyz - centers[idx]
    direction /= np.linalg.norm(direction)
    
    return float(d_spheres.min()), direction

def atom_neighbors(mol: Chem.Mol, atom_idx: int):
    atom = mol.GetAtomWithIdx(int(atom_idx))
    return [nbr.GetIdx() for nbr in atom.GetNeighbors()]

def coords_for_atoms(conf, atom_indices):
    pts = np.array([[conf.GetAtomPosition(i).x,
                     conf.GetAtomPosition(i).y,
                     conf.GetAtomPosition(i).z] for i in atom_indices], dtype=float)
    return pts

def find_carbon(mol, conf):
    
    carbon_atoms = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6]
    chosen = random.sample(carbon_atoms, 3)

    return chosen

def fit_plane_normal(points):
    if points.shape[0] < 3:
        raise ValueError("Need at least 3 points to define a plane.")

    centroid = points.mean(axis=0)
    X = points - centroid

    # SVD: last right-singular vector corresponds to smallest singular value => normal
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    normal = Vt[-1, :]
    normal /= np.linalg.norm(normal) + 1e-12
    return centroid, normal

def angle_between_vectors_deg(a, b, eps=1e-12):
    a = np.asarray(a, dtype=float).reshape(3,)
    b = np.asarray(b, dtype=float).reshape(3,)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < eps or nb < eps:
        return None  # undefined angle

    cosang = np.dot(a, b) / (na * nb)
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def compute_angle(mol, conf, atom_idx, surface_vector):
    nbrs = atom_neighbors(mol, atom_idx)
    
    c_atoms = find_carbon(mol, conf)
    
    pts = coords_for_atoms(conf, nbrs)
    c_pts = coords_for_atoms(conf, c_atoms)

    centroid, n = fit_plane_normal(c_pts)
    angle_torsion = angle_between_vectors_deg(n, surface_vector)

    p0 = coords_for_atoms(conf, [atom_idx])[0]                      
    d = np.linalg.norm(pts - p0, axis=1)
    closest_nbr = nbrs[int(np.argmin(d))]

    closest_number = mol.GetAtomWithIdx(closest_nbr).GetAtomicNum()
    
    p_closest = coords_for_atoms(conf, [closest_nbr])[0]
    bond_vec = p_closest - p0                         
    angle_bond = angle_between_vectors_deg(bond_vec, surface_vector)
    return angle_torsion, angle_bond, closest_number

def closest_atom_to_vdw(mol, centers, radii):

    conf = mol.GetConformer()
    n = mol.GetNumAtoms()

    coords = np.empty((n, 3), dtype = np.float64)

    d2 = []
    normals = []
    
    for i in range(0, n):
        p = conf.GetAtomPosition(i)
        dist, norm = signed_distance_to_vdw_surface(centers, radii, [p.x, p.y, p.z])
        d2 += [dist]
        normals += [norm]
        coords[i] = (p.x, p.y, p.z)
        
    idx = int(np.argmin(d2))
    dist = float(d2[idx])

    atom = mol.GetAtomWithIdx(idx)

    atomic_num = atom.GetAtomicNum()
    
    radius = VDW_RADII.get(atomic_num, np.nan)  # fallback if missing

    angle_torsion, angle_bond, closest_number = compute_angle(mol,conf, idx, normals[idx])

    return atom.GetSymbol(), coords[idx][0], coords[idx][1], coords[idx][2], dist, radius, angle_torsion, angle_bond, closest_number, normals[idx], coords

def rotate_vector_to_reference_frame(original_mol_coords, new_mol_coords, vector, anchor):

    P = np.asarray(original_mol_coords, dtype=float)
    Q = np.asarray(new_mol_coords, dtype=float)
    v = np.asarray(vector, dtype=float)

    if P.shape != Q.shape:
        raise ValueError("original_mol_coords and new_mol_coords must have the same shape")
    if P.ndim != 2:
        raise ValueError("Coordinate arrays must be 2D: (n_atoms, n_dims)")
    if v.shape != (P.shape[1],):
        raise ValueError(f"vector must have shape ({P.shape[1]},)")

    centroid_P = P.mean(axis=0)
    centroid_Q = Q.mean(axis=0)
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    H = P_centered.T @ Q_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_Q - R @ centroid_P
    rotated_vector = R @ v

    transformed_anchor = None
    anchor = np.asarray(anchor, dtype=float)
    if anchor.shape != (P.shape[1],):
        raise ValueError(f"anchor must have shape ({P.shape[1]},)")
    transformed_anchor = R @ anchor + t

    return rotated_vector, transformed_anchor

def add_spherical_angles(df, center=(0.0, 0.0, 0.0)):
    cx, cy, cz = center
    X = df["x"].to_numpy() - cx
    Y = df["y"].to_numpy() - cy
    Z = df["z"].to_numpy() - cz

    r = np.sqrt(X*X + Y*Y + Z*Z) + 1e-12  # avoid div by 0
    theta = np.arccos(np.clip(Z / r, -1.0, 1.0))   # polar angle in [0, pi]
    phi = np.arctan2(Y, X)                          # azimuth in (-pi, pi]
    phi = (phi + 2*np.pi) % (2*np.pi)               # to [0, 2pi)

    out = df.copy()
    out["theta"] = theta
    out["phi"] = phi
    out["r"] = r
    return out

def add_sector_ids(df, n_phi=12, n_theta=6):
    out = df.copy()
    phi_bin = np.floor(out["phi"] / (2*np.pi) * n_phi).astype(int)
    theta_bin = np.floor(out["theta"] / np.pi * n_theta).astype(int)
    theta_bin = np.clip(theta_bin, 0, n_theta-1)

    out["phi_bin"] = phi_bin
    out["theta_bin"] = theta_bin
    out["sector_id"] = out["theta_bin"] * n_phi + out["phi_bin"]  # 0..n_phi*n_theta-1
    return out