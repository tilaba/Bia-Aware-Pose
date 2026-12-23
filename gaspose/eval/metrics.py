"""
6D Pose Evaluation & Uncertainty Calibration Metrics for E1, E4, E5, E7, E8:
  - ADD / ADD-S and ADD-0.1d (LINEMOD)
  - BOP19 MSSD & MSPD recall proxies
  - E7 Quotient-space covariance calibration: NLL, chi2_{6 - dim_s} coverage (50%/90%/95%),
    and lambda_min Accuracy-Rejection curve.
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


def sample_mesh_points(vertices: np.ndarray, n_pts: int = 500, seed: int = 0) -> np.ndarray:
    if len(vertices) <= n_pts:
        return vertices.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vertices), size=n_pts, replace=False)
    return vertices[idx].astype(np.float64)


def get_symmetry_transforms(model_info: dict, n_cont_samples: int = 16) -> List[np.ndarray]:
    """Build list of 4x4 symmetry matrices (in meters) from BOP models_info.json."""
    syms = [np.eye(4, dtype=np.float64)]
    for mat in model_info.get("symmetries_discrete", []):
        M = np.asarray(mat, dtype=np.float64).reshape(4, 4)
        M[:3, 3] *= 1e-3  # mm -> m
        syms.append(M)
    for cont in model_info.get("symmetries_continuous", []):
        axis = np.asarray(cont["axis"], dtype=np.float64)
        axis /= np.linalg.norm(axis) + 1e-12
        offset = np.asarray(cont.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64) * 1e-3
        K_ax = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        for k in range(1, n_cont_samples):
            ang = 2.0 * math.pi * k / n_cont_samples
            R = np.eye(3) + math.sin(ang) * K_ax + (1.0 - math.cos(ang)) * (K_ax @ K_ax)
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = R
            M[:3, 3] = offset - R @ offset
            syms.append(M)
    return syms


def compute_pose_metrics(
    T_est: np.ndarray,
    T_gt: np.ndarray,
    pts_m: np.ndarray,
    d_obj: float,
    K: np.ndarray,
    sym_mats: List[np.ndarray],
) -> Dict[str, float]:
    """
    Compute ADD(-S), ADD-0.1d, MSSD recall (BOP19 thresholds 0.05..0.50 d_obj),
    MSPD recall (BOP19 thresholds 5..50 r_px), translation error (mm), rotation error (deg).
    """
    pts_est = (T_est[:3, :3] @ pts_m.T).T + T_est[:3, 3]
    best_add = float("inf")
    best_mssd = float("inf")
    best_mspd = float("inf")
    best_rot_deg = float("inf")

    # Project estimated points once
    p_est_h = (K @ pts_est.T).T
    uv_est = p_est_h[:, :2] / np.maximum(p_est_h[:, 2:3], 1e-4)

    for S in sym_mats:
        T_s = T_gt @ S
        pts_gt_s = (T_s[:3, :3] @ pts_m.T).T + T_s[:3, 3]
        dists = np.linalg.norm(pts_est - pts_gt_s, axis=1)
        add_s = float(dists.mean())
        mssd_s = float(dists.max())
        if add_s < best_add:
            best_add = add_s
        if mssd_s < best_mssd:
            best_mssd = mssd_s

        p_gt_h = (K @ pts_gt_s.T).T
        uv_gt = p_gt_h[:, :2] / np.maximum(p_gt_h[:, 2:3], 1e-4)
        mspd_s = float(np.linalg.norm(uv_est - uv_gt, axis=1).max())
        if mspd_s < best_mspd:
            best_mspd = mspd_s

        dR = T_est[:3, :3] @ T_s[:3, :3].T
        cos_a = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
        rot_deg = math.degrees(math.acos(cos_a))
        if rot_deg < best_rot_deg:
            best_rot_deg = rot_deg

    # BOP19 MSSD thresholds: 0.05 to 0.50 step 0.05 of object diameter
    mssd_thrs = np.linspace(0.05, 0.50, 10) * d_obj
    ar_mssd = float(np.mean(best_mssd < mssd_thrs))

    # BOP19 MSPD thresholds: 5 to 50 step 5 (scaled by image width / 640)
    mspd_thrs = np.linspace(5.0, 50.0, 10)
    ar_mspd = float(np.mean(best_mspd < mspd_thrs))

    ar_bop = 0.5 * (ar_mssd + ar_mspd)
    add_01d = float(best_add < 0.10 * d_obj)
    trans_err_mm = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * 1000.0)
    tz_err_mm = float((T_est[2, 3] - T_gt[2, 3]) * 1000.0)

    return {
        "add_m": best_add,
        "add_01d": add_01d,
        "mssd_m": best_mssd,
        "mspd_px": best_mspd,
        "ar_mssd": ar_mssd,
        "ar_mspd": ar_mspd,
        "ar_bop": ar_bop,
        "rot_err_deg": best_rot_deg,
        "trans_err_mm": trans_err_mm,
        "tz_err_mm": tz_err_mm,
    }


def compute_quotient_calibration(
    T_est: np.ndarray,
    T_gt: np.ndarray,
    H_eff: np.ndarray,
    U_perp: np.ndarray,
    cov_scale: float = 1.0,
) -> Dict[str, float]:
    """
    E7 Quotient-space covariance calibration on U_perp (dim k = 6 - dim_s):
      xi_err = log(T_est T_gt^-1)^v,  xi_q = U_perp^T xi_err
      H_q = (U_perp^T H_eff U_perp) / cov_scale
      d_M^2 = xi_q^T H_q xi_q  ~ chi2_k
      NLL = 0.5 * (d_M^2 - log det(H_q) + k * log(2*pi))
    """
    dR = T_est[:3, :3] @ T_gt[:3, :3].T
    cos_a = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
    ang = math.acos(cos_a)
    if ang < 1e-6:
        omega = np.zeros(3, dtype=np.float64)
    else:
        omega = (ang / (2.0 * math.sin(ang))) * np.array(
            [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]],
            dtype=np.float64,
        )
    v = T_est[:3, 3] - dR @ T_gt[:3, 3]
    xi = np.concatenate([omega, v])
    xi_q = U_perp.T @ xi
    k = len(xi_q)

    H_q = U_perp.T @ H_eff @ U_perp
    H_q = 0.5 * (H_q + H_q.T) / max(cov_scale, 1e-6)
    eigvals = np.linalg.eigvalsh(H_q)
    H_q_pd = H_q + max(1e-6 - float(eigvals.min()), 1e-6) * np.eye(k)

    d_m2 = float(xi_q.T @ H_q_pd @ xi_q)
    sign, logdet = np.linalg.slogdet(H_q_pd)
    nll = 0.5 * (d_m2 - float(logdet) + k * math.log(2.0 * math.pi))

    return {
        "df": k,
        "d_m2": d_m2,
        "nll": nll,
        "cov50": float(d_m2 <= stats.chi2.ppf(0.50, df=k)),
        "cov90": float(d_m2 <= stats.chi2.ppf(0.90, df=k)),
        "cov95": float(d_m2 <= stats.chi2.ppf(0.95, df=k)),
    }
