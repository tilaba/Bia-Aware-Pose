"""
Core mathematical primitives for GASPose (PDF Sections 2.1-2.4 & 4.2):
  - Symmetry-quotient orthogonal basis U_perp
  - Visible geometry point-to-plane Hessian H_vis
  - Amodal support virtual point-to-plane Hessian H_amo (Clarke subdifferential centroid + Lemma 1)
  - Zero-cost analytical bbox Jacobian J_b from 4 axis support directions
  - Dimensionless quotient identifiability diagnostics (D^-1 H D^-1)
  - GFC BLUE fusion with degeneracy fallback
  - Exact OLS with HC3 robust standard errors (statsmodels-free)
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


def project_jacobian(Y: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Pinhole projection Jacobian J_pi(Y) in R^{2x3} satisfying J_pi(Y) Y = 0.
    @Y: (3,) camera-frame 3D point in meters.
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    y1, y2, y3 = float(Y[0]), float(Y[1]), max(float(Y[2]), 1e-6)
    inv_z = 1.0 / y3
    return np.array(
        [
            [fx * inv_z, 0.0, -fx * y1 * inv_z * inv_z],
            [0.0, fy * inv_z, -fy * y2 * inv_z * inv_z],
        ],
        dtype=np.float64,
    )


def build_symmetry_orth_basis(
    sym_continuous_list: Optional[List[dict]],
    R_gt: np.ndarray,
    t_gt: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """
    Build orthonormal basis U_perp in R^{6 x (6 - dim_s)} orthogonal to camera-frame
    continuous symmetry subspace s = Ad_T g_sym (PDF Section 4.2).
    """
    if not sym_continuous_list:
        return np.eye(6, dtype=np.float64), 0
    Ad_T = np.zeros((6, 6), dtype=np.float64)
    Ad_T[:3, :3] = R_gt
    Ad_T[3:, 3:] = R_gt
    t_hat = np.array(
        [
            [0.0, -t_gt[2], t_gt[1]],
            [t_gt[2], 0.0, -t_gt[0]],
            [-t_gt[1], t_gt[0], 0.0],
        ],
        dtype=np.float64,
    )
    Ad_T[3:, :3] = t_hat @ R_gt
    cols = []
    for sym in sym_continuous_list:
        axis = np.asarray(sym["axis"], dtype=np.float64)
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        # Note: BOP models_info.json stores offset in mm -> convert to meters
        offset = np.asarray(sym.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64) * 1e-3
        cols.append(Ad_T @ np.concatenate([axis, np.cross(offset, axis)]))
    U, s_vals, _ = np.linalg.svd(np.stack(cols, axis=1), full_matrices=True)
    dim_s = int(np.sum(s_vals > 1e-6))
    return U[:, dim_s:], dim_s


def uniform_support_directions(K_dirs: int = 16) -> np.ndarray:
    """
    K_dirs unit 2D directions on S^1 ensuring +-e_x, +-e_y are included when K_dirs is a multiple of 4.
    For K_dirs = 4: [e_x, e_y, -e_x, -e_y] (strictly reduces to amodal bbox).
    """
    angles = np.linspace(0.0, 2.0 * math.pi, K_dirs, endpoint=False)
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float64)


def compute_H_vis(
    xyz_cam: np.ndarray,
    normal_cam: np.ndarray,
    mask_visib: np.ndarray,
    sigma_g: float = 0.005,
    max_points: int = 4096,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Assemble visible geometry point-to-plane information matrix:
      H_vis = sum_i w_i j_i j_i^T,  j_i = [Y_i x n_i ; n_i]
    @xyz_cam: (H, W, 3) camera-frame 3D points (meters)
    @normal_cam: (H, W, 3) unit surface normals in camera frame
    @mask_visib: (H, W) bool mask of visible object surface
    """
    valid = (
        mask_visib
        & (xyz_cam[..., 2] > 0.05)
        & (np.linalg.norm(normal_cam, axis=-1) > 0.5)
    )
    pts = xyz_cam[valid].astype(np.float64)
    nrms = normal_cam[valid].astype(np.float64)
    if len(pts) < 3:
        return np.zeros((6, 6), dtype=np.float64)

    nrms = nrms / (np.linalg.norm(nrms, axis=-1, keepdims=True) + 1e-12)
    if len(pts) > max_points:
        if rng is None:
            rng = np.random.default_rng(0)
        idx = rng.choice(len(pts), size=max_points, replace=False)
        pts = pts[idx]
        nrms = nrms[idx]

    # Weight per point normalized so total weight scales reasonably with visibility
    # Use inverse variance 1 / (sigma_g^2 * N_ref) with N_ref = 1000 so H_vis and H_amo are well-scaled
    w_pt = 1.0 / (sigma_g * sigma_g * 1000.0)
    J = np.concatenate([np.cross(pts, nrms), nrms], axis=1)  # (M, 6)
    H_vis = w_pt * (J.T @ J)
    return 0.5 * (H_vis + H_vis.T)


def compute_H_amo(
    xyz_render: np.ndarray,
    mask_render: np.ndarray,
    K: np.ndarray,
    directions: Optional[np.ndarray] = None,
    eps_px: float = 0.5,
    sigma_h: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assemble amodal support virtual point-to-plane information matrix (Lemma 1 & Prop. 2):
      g_d = [Y_bar_d^* x n_tilde_d ; n_tilde_d],  n_tilde_d = J_pi(Y_bar_d^*)^T d
    Uses Clarke subdifferential smoothing: 3D centroid of all rendered silhouette pixels
    within d^T u >= h_max - eps_px.
    @xyz_render: (H, W, 3) rendered camera-frame 3D XYZ map (in full-image coordinates)
    @mask_render: (H, W) bool mask
    @K: (3, 3) full-image intrinsics
    Returns (H_amo (6,6), G (K_dirs, 6), h_vals (K_dirs,))
    """
    if directions is None:
        directions = uniform_support_directions(16)
    K_dirs = len(directions)
    valid = mask_render & (xyz_render[..., 2] > 0.05)
    if int(valid.sum()) < 3:
        return np.zeros((6, 6), dtype=np.float64), np.zeros((K_dirs, 6)), np.zeros(K_dirs)

    pts = xyz_render[valid].astype(np.float64)  # (M, 3)
    proj = (K @ pts.T).T
    uvs = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-6)  # (M, 2)

    G = np.zeros((K_dirs, 6), dtype=np.float64)
    h_vals = np.zeros(K_dirs, dtype=np.float64)
    for k, d in enumerate(directions):
        scores = uvs @ d  # (M,)
        h_max = float(scores.max())
        h_vals[k] = h_max
        sel = scores >= (h_max - eps_px)
        Y_bar = pts[sel].mean(axis=0)  # Clarke subdifferential centroid
        J_pi = project_jacobian(Y_bar, K)
        n_tilde = J_pi.T @ d  # (3,)
        G[k, :3] = np.cross(Y_bar, n_tilde)
        G[k, 3:] = n_tilde

    w_d = 1.0 / (sigma_h * sigma_h)
    H_amo = w_d * (G.T @ G)
    return 0.5 * (H_amo + H_amo.T), G, h_vals


def compute_Jb_from_render(
    xyz_render: np.ndarray,
    mask_render: np.ndarray,
    K: np.ndarray,
    eps_px: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-cost analytical bbox Jacobian J_b in R^{4x6} for b = [x_min, y_min, x_max, y_max]
    by reusing Lemma 1 gradients along [-e_x, -e_y, +e_x, +e_y] (PDF Section 2.3).
    Note: x_min = -h(-e_x), y_min = -h(-e_y), x_max = h(+e_x), y_max = h(+e_y).
    Returns (b_xyxy (4,), J_b (4, 6)).
    """
    dirs = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    _, G, h_vals = compute_H_amo(xyz_render, mask_render, K, directions=dirs, eps_px=eps_px)
    signs = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    b_xyxy = signs * h_vals
    J_b = signs[:, None] * G
    return b_xyxy, J_b


def diagnose_identifiability(
    H_vis: np.ndarray,
    H_amo: np.ndarray,
    U_perp: np.ndarray,
    d_obj: float,
) -> Dict[str, float]:
    """
    Dimensionless quotient-space identifiability diagnostic (PDF Section 4.2):
      D = diag(d_obj I_3, I_3), evaluate spectrum of U_perp^T (D^-1 H D^-1) U_perp.
    """
    D_inv = np.diag([1.0 / max(d_obj, 1e-4)] * 3 + [1.0] * 3)
    Hv = U_perp.T @ (D_inv @ H_vis @ D_inv) @ U_perp
    Hc = U_perp.T @ (D_inv @ (H_vis + H_amo) @ D_inv) @ U_perp
    ev = np.linalg.eigvalsh(0.5 * (Hv + Hv.T))
    ec = np.linalg.eigvalsh(0.5 * (Hc + Hc.T))
    lmin_v = max(float(ev[0]), 1e-12)
    lmin_c = max(float(ec[0]), 1e-12)
    lmax_v = max(float(ev[-1]), 1e-12)
    lmax_c = max(float(ec[-1]), 1e-12)
    return {
        "lmin_vis": lmin_v,
        "lmin_comb": lmin_c,
        "cond_vis": lmax_v / lmin_v,
        "cond_comb": lmax_c / lmin_c,
        "rank_gain_log": math.log(lmin_c / lmin_v),
    }


def check_block_diagonal_assumption(rot_res: np.ndarray, tr_res: np.ndarray) -> float:
    """
    Empirical off-diagonal correlation ratio r_off = ||S_rt||_F / sqrt(||S_rr||_F ||S_tt||_F)
    (PDF Section 4.2, verifying Proposition 6 block-diagonal noise assumption).
    """
    X = np.concatenate([rot_res, tr_res], axis=1)
    Sigma = np.cov(X, rowvar=False)
    S_rr, S_tt, S_rt = Sigma[:3, :3], Sigma[3:, 3:], Sigma[:3, 3:]
    return float(
        np.linalg.norm(S_rt, "fro")
        / math.sqrt(np.linalg.norm(S_rr, "fro") * np.linalg.norm(S_tt, "fro") + 1e-12)
    )


def gfc_blue_fusion(
    b_render_xyxy: np.ndarray,
    Sigma_R: np.ndarray,
    b_amo_xyxy: np.ndarray,
    Sigma_A: np.ndarray,
    img_w: int = 640,
    img_h: int = 480,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """
    GFC BLUE fusion of rendered bbox and amodal/detected bbox (Proposition 5, PDF Section 2.3 & 3):
      b* = (Sigma_R^-1 + Sigma_A^-1)^-1 (Sigma_R^-1 b_R + Sigma_A^-1 b_A)
    With degeneracy fallback when w* < 8.0 or aspect_ratio > 8.0 or out-of-bounds.
    Returns (b_star_xyxy, Sigma_post, alpha_render_weight, did_fallback).
    """
    eps_eye = 1e-4 * np.eye(4, dtype=np.float64)
    P_R = np.linalg.inv(Sigma_R + eps_eye)
    P_A = np.linalg.inv(Sigma_A + eps_eye)
    P_post = P_R + P_A
    Sigma_post = np.linalg.inv(P_post)
    b_star = Sigma_post @ (P_R @ b_render_xyxy + P_A @ b_amo_xyxy)

    tr_R = float(np.trace(P_R))
    tr_A = float(np.trace(P_A))
    alpha_render = tr_R / max(tr_R + tr_A, 1e-12)

    w_star = b_star[2] - b_star[0]
    h_star = b_star[3] - b_star[1]
    ar = max(w_star, h_star) / max(min(w_star, h_star), 1e-6) if (w_star > 0 and h_star > 0) else 999.0
    oob = (b_star[2] < 0) or (b_star[0] > img_w) or (b_star[3] < 0) or (b_star[1] > img_h)
    if w_star < 8.0 or h_star < 8.0 or ar > 8.0 or oob:
        return b_render_xyxy.copy(), Sigma_R.copy(), 1.0, True
    return b_star, Sigma_post, alpha_render, False


def ols_hc3(y: np.ndarray, X: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Exact OLS with MacKinnon & White (1985) HC3 heteroskedasticity-consistent covariance.
    @y: (N,) response
    @X: (N, p) design matrix (include column of 1s for intercept)
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat
    # Hat matrix diagonal h_ii = sum_j (X @ XtX_inv)_ij * X_ij
    H_diag = np.sum((X @ XtX_inv) * X, axis=1)
    denom = np.maximum(1.0 - H_diag, 1e-6)
    weights = (resid / denom) ** 2
    meat = X.T @ (weights[:, None] * X)
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-18))
    t_vals = beta / se
    df = max(n - p, 1)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "params": beta,
        "se": se,
        "t_vals": t_vals,
        "p_vals": p_vals,
        "r2": r2,
        "n": n,
    }
