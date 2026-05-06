"""SPAND — Spatial Autocorrelation Normalized by expression Density.

Adapted from Path2Space SPAND.py (inference only).
Computes Global Moran's I / mean(gene expression) for spatial pattern analysis.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("path2space.spand")


def compute_spand(
    predictions_df: pd.DataFrame,
    gene: str,
    x_col: str = "x",
    y_col: str = "y",
) -> float:
    """Calculate SPAND for a gene on a single slide.

    SPAND = Moran's I / mean(gene expression), measuring spatial
    autocorrelation normalized by expression density.

    Args:
        predictions_df: DataFrame with gene columns plus x, y coordinate columns.
        gene: Gene name to analyze.
        x_col: Column name for x spatial coordinate.
        y_col: Column name for y spatial coordinate.

    Returns:
        SPAND value (float), or NaN if computation fails.
    """
    from libpysal import weights
    from esda import Moran

    if gene not in predictions_df.columns:
        logger.warning("Gene '%s' not found in predictions", gene)
        return np.nan

    values = predictions_df[gene]
    positions = predictions_df[[x_col, y_col]]

    df = pd.concat([values, positions], axis=1)
    df = df.pivot(index=x_col, columns=y_col, values=gene)

    gene_array = df.to_numpy().astype(np.float64)
    flat_array = gene_array.flatten()
    nans_mask = ~np.isnan(flat_array)
    valid_array = flat_array[nans_mask]

    if len(valid_array) == 0:
        return np.nan

    mean_expr = valid_array.mean()
    if mean_expr == 0:
        return np.nan

    # Spatial weights matrix (rook contiguity on 2D grid)
    w_full = weights.lat2W(gene_array.shape[0], gene_array.shape[1], silence_warnings=True)

    valid_ids = np.where(nans_mask)[0]
    valid_neighs = {i: [j for j in w_full.neighbors[i] if nans_mask[j]] for i in valid_ids}
    w_valid = weights.W(valid_neighs)

    morans_i = Moran(valid_array, w_valid).I
    spand = morans_i / mean_expr

    return spand


def compute_spand_top_genes(
    predictions_df: pd.DataFrame,
    genes: list,
    x_col: str = "x",
    y_col: str = "y",
    top_n: int = 5,
) -> list:
    """Compute SPAND for all genes, return top N by SPAND value.

    Args:
        predictions_df: DataFrame with gene columns plus x, y.
        genes: List of gene names to evaluate.
        x_col: Column name for x coordinate.
        y_col: Column name for y coordinate.
        top_n: Number of top genes to return.

    Returns:
        List of (gene_name, spand_value) tuples, sorted descending.
    """
    results = []
    for gene in genes:
        try:
            val = compute_spand(predictions_df, gene, x_col, y_col)
            if not np.isnan(val):
                results.append((gene, val))
        except Exception as e:
            logger.debug("SPAND failed for %s: %s", gene, e)

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]
