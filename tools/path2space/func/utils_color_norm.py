"""
Macenko stain normalization for H&E histology images.

Based on: M. Macenko et al., 'A method for normalizing histology slides
for quantitative analysis', IEEE ISBI 2009, pp. 1107-1110.

Uses spams if available; falls back to scipy NNLS otherwise.
"""

from __future__ import division

import numpy as np
import cv2 as cv

# ---------------------------------------------------------------------------
# spams vs scipy fallback for stain concentration estimation
# ---------------------------------------------------------------------------
try:
    import spams

    def _get_concentrations(I, stain_matrix, lamda=0.01):
        OD = _RGB_to_OD(I).reshape((-1, 3))
        return spams.lasso(OD.T, D=stain_matrix.T, mode=2, lambda1=lamda, pos=True).toarray().T

except ImportError:
    from scipy.optimize import nnls as _nnls

    def _get_concentrations(I, stain_matrix, lamda=0.01):
        OD = _RGB_to_OD(I).reshape((-1, 3))
        D = stain_matrix.T  # (3, 2)
        result = np.zeros((OD.shape[0], stain_matrix.shape[0]))
        for i in range(OD.shape[0]):
            result[i], _ = _nnls(D, OD[i])
        return result


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _standardize_brightness(I):
    p = np.percentile(I, 95)
    return np.clip(I * 255.0 / p, 0, 255).astype(np.uint8)


def _remove_zeros(I):
    mask = I == 0
    I[mask] = 1
    return I


def _RGB_to_OD(I):
    I = _remove_zeros(I)
    return -1 * np.log(I / 255)


def _OD_to_RGB(OD):
    return (255 * np.exp(-1 * OD)).astype(np.uint8)


def _normalize_rows(A):
    return A / np.linalg.norm(A, axis=1)[:, None]


def _get_stain_matrix(I, beta=0.15, alpha=1):
    OD = _RGB_to_OD(I).reshape((-1, 3))
    OD = OD[(OD > beta).any(axis=1), :]
    _, V = np.linalg.eigh(np.cov(OD, rowvar=False))
    V = V[:, [2, 1]]
    if V[0, 0] < 0:
        V[:, 0] *= -1
    if V[0, 1] < 0:
        V[:, 1] *= -1
    That = np.dot(OD, V)
    phi = np.arctan2(That[:, 1], That[:, 0])
    minPhi = np.percentile(phi, alpha)
    maxPhi = np.percentile(phi, 100 - alpha)
    v1 = np.dot(V, np.array([np.cos(minPhi), np.sin(minPhi)]))
    v2 = np.dot(V, np.array([np.cos(maxPhi), np.sin(maxPhi)]))
    if v1[0] > v2[0]:
        HE = np.array([v1, v2])
    else:
        HE = np.array([v2, v1])
    return _normalize_rows(HE)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class macenko_normalizer:
    """Macenko stain normalizer for H&E images."""

    def __init__(self):
        self.stain_matrix_target = np.array(
            [[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]],
            dtype=np.float32,
        ).T
        self.target_concentrations = None

    def fit(self, target):
        target = _standardize_brightness(target)
        self.stain_matrix_target = _get_stain_matrix(target)
        self.target_concentrations = _get_concentrations(target, self.stain_matrix_target)

    def transform(self, I):
        I = _standardize_brightness(I)
        stain_matrix_source = _get_stain_matrix(I)
        source_concentrations = _get_concentrations(I, stain_matrix_source)
        maxC_source = np.percentile(source_concentrations, 99, axis=0).reshape((1, 2))
        maxC_target = np.array([1.9705, 1.0308], dtype=float).reshape((1, 2))
        source_concentrations *= maxC_target / maxC_source
        return (
            255
            * np.exp(-1 * np.dot(source_concentrations, self.stain_matrix_target).reshape(I.shape))
        ).astype(np.uint8)

    def hematoxylin(self, I):
        I = _standardize_brightness(I)
        h, w, c = I.shape
        stain_matrix_source = _get_stain_matrix(I)
        source_concentrations = _get_concentrations(I, stain_matrix_source)
        H = source_concentrations[:, 0].reshape(h, w)
        H = np.exp(-1 * H)
        return H
