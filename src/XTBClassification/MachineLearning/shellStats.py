from scipy.spatial import cKDTree
import numpy as np
import pandas as pd

def shell_stats(
        esp_df: pd.DataFrame,
        points_df: pd.DataFrame,
        r_min=0.2,
        r_max=2.0,
        n_radii=20,
        tol=0.1,
        esp_cols=("x", "y", "z"),
        esp_val_col="esp",
        eldens_val_col="eldens",
        point_cols=("x", "y", "z"),
        chunk_size=500,
    ):

    radii = np.geomspace(r_min, r_max, n_radii)
    radii = np.asarray(radii, dtype=np.float64)
    K = radii.shape[0]

    esp_xyz = esp_df.loc[:, esp_cols].to_numpy(dtype=np.float64, copy=False)
    esp_val = esp_df.loc[:, esp_val_col].to_numpy(dtype=np.float64, copy=False)
    eldens_val = esp_df.loc[:, eldens_val_col].to_numpy(dtype=np.float64, copy=False)

    pts_xyz = points_df.loc[:, point_cols].to_numpy(dtype=np.float64, copy=False)
    N = pts_xyz.shape[0]

    tree = cKDTree(esp_xyz)

    esp_mean_out = np.full((N, K), np.nan, dtype=np.float64)
    esp_std_out  = np.full((N, K), np.nan, dtype=np.float64)

    eldens_mean_out = np.full((N, K), np.nan, dtype=np.float64)
    eldens_std_out  = np.full((N, K), np.nan, dtype=np.float64)

    max_search = float(radii.max() + tol)

    for start in trange(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk = pts_xyz[start:end]

        neigh_lists = tree.query_ball_point(chunk, r=max_search)

        for i, idxs in enumerate(neigh_lists):
            if not idxs:
                continue

            idxs = np.asarray(idxs, dtype=np.int64)

            vec = esp_xyz[idxs] - chunk[i]
            d = np.linalg.norm(vec, axis=1)

            j = np.argmin(np.abs(d[:, None] - radii[None, :]), axis=1)
            ok = np.abs(d - radii[j]) <= tol
            if not np.any(ok):
                continue

            j = j[ok]
            v_esp = esp_val[idxs][ok]
            v_den = eldens_val[idxs][ok]

            counts = np.bincount(j, minlength=K).astype(np.float64)
            mask = counts > 0

            sums_esp   = np.bincount(j, weights=v_esp, minlength=K)
            sumsqs_esp = np.bincount(j, weights=v_esp * v_esp, minlength=K)

            mu_esp = np.full(K, np.nan, dtype=np.float64)
            sd_esp = np.full(K, np.nan, dtype=np.float64)

            mu_esp[mask] = sums_esp[mask] / counts[mask]
            var_esp = np.full(K, np.nan, dtype=np.float64)
            var_esp[mask] = sumsqs_esp[mask] / counts[mask] - mu_esp[mask] ** 2
            var_esp[mask] = np.maximum(var_esp[mask], 0.0)
            sd_esp[mask] = np.sqrt(var_esp[mask])

            sums_den   = np.bincount(j, weights=v_den, minlength=K)
            sumsqs_den = np.bincount(j, weights=v_den * v_den, minlength=K)

            mu_den = np.full(K, np.nan, dtype=np.float64)
            sd_den = np.full(K, np.nan, dtype=np.float64)

            mu_den[mask] = sums_den[mask] / counts[mask]
            var_den = np.full(K, np.nan, dtype=np.float64)
            var_den[mask] = sumsqs_den[mask] / counts[mask] - mu_den[mask] ** 2
            var_den[mask] = np.maximum(var_den[mask], 0.0)
            sd_den[mask] = np.sqrt(var_den[mask])

            row = start + i
            esp_mean_out[row, :] = mu_esp
            esp_std_out[row, :]  = sd_esp
            eldens_mean_out[row, :] = mu_den
            eldens_std_out[row, :]  = sd_den

    return radii, esp_mean_out, esp_std_out, eldens_mean_out, eldens_std_out

def shell_stats_single(
    point,
    input_dict,
    r_min = 0.2,
    r_max = 2,
    n_radii = 20,
    tol=0.1
):
    radii = np.geomspace(r_min, r_max, n_radii)
    radii = np.asarray(radii, dtype=np.float64)

    tree = input_dict["tree"]
    esp_xyz = input_dict["xyz"]
    esp_val = input_dict["esp"]
    eldens_val = input_dict["eldens"]

    K = len(radii)
    max_search = radii.max() + tol

    idxs = tree.query_ball_point(point, r=max_search)

    esp_mean = np.full(K, np.nan)
    esp_std = np.full(K, np.nan)
    eldens_mean = np.full(K, np.nan)
    eldens_std = np.full(K, np.nan)

    if len(idxs) == 0:
        return esp_mean, esp_std, eldens_mean, eldens_std

    idxs = np.asarray(idxs, dtype=np.int64)

    vec = esp_xyz[idxs] - point
    d = np.linalg.norm(vec, axis=1)

    j = np.argmin(np.abs(d[:, None] - radii[None, :]), axis=1)
    ok = np.abs(d - radii[j]) <= tol

    if not np.any(ok):
        return esp_mean, esp_std, eldens_mean, eldens_std

    j = j[ok]
    v_esp = esp_val[idxs][ok]
    v_den = eldens_val[idxs][ok]

    counts = np.bincount(j, minlength=K).astype(float)
    mask = counts > 0

    sums = np.bincount(j, weights=v_esp, minlength=K)
    sumsqs = np.bincount(j, weights=v_esp * v_esp, minlength=K)

    esp_mean[mask] = sums[mask] / counts[mask]
    var = sumsqs[mask] / counts[mask] - esp_mean[mask] ** 2
    esp_std[mask] = np.sqrt(np.maximum(var, 0))

    sums = np.bincount(j, weights=v_den, minlength=K)
    sumsqs = np.bincount(j, weights=v_den * v_den, minlength=K)

    eldens_mean[mask] = sums[mask] / counts[mask]
    var = sumsqs[mask] / counts[mask] - eldens_mean[mask] ** 2
    eldens_std[mask] = np.sqrt(np.maximum(var, 0))

    return esp_mean, esp_std, eldens_mean, eldens_std

def construct_tree(esp_df):
    esp_xyz = esp_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    esp_val = esp_df["esp"].to_numpy(dtype=np.float64)
    eldens_val = esp_df["eldens"].to_numpy(dtype=np.float64)

    tree = cKDTree(esp_xyz)

    return {"tree": tree, "xyz": esp_xyz, "esp": esp_val, "eldens":eldens_val}

def sample_points_step(anchor, vector, n, step):
    direction = vector / np.linalg.norm(vector)
    distances = np.arange(n) * step
    return anchor + distances[:, None] * direction

def shell_stats_vector(
    anchor,
    vector,
    input_dict,
    r_min = 0.3,
    r_max = 2,
    n_radii = 4,
    n_points = 5,
    offset = 0.3,
    tol=0.1):

    points = sample_points_step(anchor, vector, n_points, offset)

    esp_means = []
    esp_stds = []
    eldens_means = []
    eldens_stds = []

    for point in points:
        esp_mean, esp_std, eldens_mean, eldens_std = shell_stats_single(
            point, input_dict, r_min, r_max, n_radii
        )

        esp_means.extend(esp_mean)
        esp_stds.extend(esp_std)
        eldens_means.extend(eldens_mean)
        eldens_stds.extend(eldens_std)

    esp_means = np.array(esp_means).ravel()
    esp_stds = np.array(esp_stds).ravel()
    eldens_means = np.array(eldens_means).ravel()
    eldens_stds = np.array(eldens_stds).ravel()

    feature_vector = np.concatenate([
        esp_means,
        esp_stds,
        eldens_means,
        eldens_stds
    ])

    return feature_vector

