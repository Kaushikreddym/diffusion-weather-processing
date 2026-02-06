#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clustering and preprocessing functions for Cybench data predictability analysis
Adapted from predictability_paper-main for use with Cybench wheat yield data

Author: Adapted for cybench data
Date: January 2026
"""

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy


def reshape_data_for_clustering(data_matrix):
    """
    Reshape data for clustering analysis
    
    Parameters:
    -----------
    data_matrix : array or xarray
        Input data to reshape
    
    Returns:
    --------
    reshaped_data : array
        Reshaped data suitable for clustering
    """
    if hasattr(data_matrix, 'values'):
        data = data_matrix.values
    else:
        data = data_matrix
    
    if len(data.shape) == 3:
        nt, ny, nx = data.shape
        data = np.reshape(data, [nt, ny*nx], order='F')
    
    return data


def calculate_regime_length(labels):
    """
    Calculate the length of consecutive regime occurrences
    
    Parameters:
    -----------
    labels : array
        Cluster labels for each time step
    
    Returns:
    --------
    lengths_df : DataFrame
        DataFrame with regime and length columns
    """
    j = 1
    l = labels[0]
    lengths = []

    for i in range(len(labels) - 1):
        if labels[i + 1] == labels[i]:
            j = j + 1
        else:
            lengths.append(pd.DataFrame(data={"Regime": [l], "Length": [j]}))
            l = labels[i + 1]
            j = 1
    
    # Add the last regime
    lengths.append(pd.DataFrame(data={"Regime": [l], "Length": [j]}))
    
    lengths_df = pd.concat(lengths, ignore_index=True)
    return lengths_df


def calculate_conditional_probability(
    weather_labels, 
    yield_labels, 
    n_weather_regimes, 
    n_yield_regimes
):
    """
    Calculate P(yield_regime | weather_regime)
    
    Parameters:
    -----------
    weather_labels : array
        Weather regime labels
    yield_labels : array
        Yield regime labels
    n_weather_regimes : int
        Number of weather regimes
    n_yield_regimes : int
        Number of yield regimes
    
    Returns:
    --------
    conditional_prob_df : DataFrame
        Conditional probabilities
    """
    conditional_probabilities = []
    
    for wr in range(n_weather_regimes):
        for yr in range(n_yield_regimes):
            # P(yield_regime | weather_regime)
            mask = weather_labels == wr
            if mask.sum() > 0:
                prob = (yield_labels[mask] == yr).mean()
            else:
                prob = 0
            
            conditional_probabilities.append({
                'weather_regime': wr,
                'yield_regime': yr,
                'probability': prob,
                'count': mask.sum()
            })
    
    conditional_prob_df = pd.DataFrame(conditional_probabilities)
    return conditional_prob_df


def eof_analysis(data, n_components):
    """
    Perform EOF (Empirical Orthogonal Function) analysis using PCA
    
    Parameters:
    -----------
    data : xarray or array
        Input data (time, lat, lon) or (time, features)
    n_components : int
        Number of EOFs to compute
    
    Returns:
    --------
    eofs : array
        EOF patterns
    variance_fraction : array
        Variance explained by each EOF
    pcs : array
        Principal component time series
    reconstruction : array
        Reconstructed data
    """
    # Reshape if needed
    if hasattr(data, 'values'):
        data_array = data.values
    else:
        data_array = data
    
    original_shape = data_array.shape
    
    if len(data_array.shape) == 3:
        nt, ny, nx = data_array.shape
        data_reshaped = np.reshape(data_array, [nt, ny * nx], order='F')
    else:
        data_reshaped = data_array
        nt = data_array.shape[0]
    
    # Standardize
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_reshaped)
    
    # PCA
    pca = PCA(n_components=n_components)
    pcs = pca.fit_transform(data_scaled)
    
    # EOFs are the components
    eofs = pca.components_
    variance_fraction = pca.explained_variance_ratio_
    
    # Reconstruction
    reconstruction = pca.inverse_transform(pcs)
    reconstruction = scaler.inverse_transform(reconstruction)
    
    # Reshape EOFs back to spatial grid if applicable
    if len(original_shape) == 3:
        eofs_reshaped = np.reshape(
            eofs, 
            [n_components, original_shape[1], original_shape[2]], 
            order='F'
        )
        reconstruction_reshaped = np.reshape(
            reconstruction, 
            original_shape, 
            order='F'
        )
    else:
        eofs_reshaped = eofs
        reconstruction_reshaped = reconstruction
    
    return eofs_reshaped, variance_fraction, pcs, reconstruction_reshaped


def reshape_centroids(k, kmeans_centers, eofs, pc_number):
    """
    Reshape cluster centroids from PC space back to original space
    
    Parameters:
    -----------
    k : int
        Number of clusters
    kmeans_centers : array
        Cluster centers in PC space
    eofs : array
        EOF patterns
    pc_number : int
        Number of PCs used
    
    Returns:
    --------
    centroids_original : array
        Centroids in original space
    """
    centroids_list = []
    
    for i in range(k):
        centroid = np.zeros_like(eofs[0])
        for j in range(pc_number):
            centroid = centroid + kmeans_centers[i, j] * eofs[j]
        centroids_list.append(centroid)
    
    centroids_original = np.array(centroids_list)
    return centroids_original


def calculate_anomalies(x):
    """
    Calculate anomalies by removing the mean
    
    Parameters:
    -----------
    x : array or xarray
        Input data
    
    Returns:
    --------
    anomalies : array or xarray
        Anomalies (x - mean)
    """
    if hasattr(x, 'mean'):
        # xarray
        return x - x.mean(dim='time')
    else:
        # numpy
        return x - x.mean(axis=0)


def preprocess_cybench_meteo(
    meteo_df, 
    variable, 
    months_filter=None, 
    anomalies=False,
    normalization=False
):
    """
    Preprocess Cybench meteorological data
    
    Parameters:
    -----------
    meteo_df : DataFrame
        Cybench meteo data
    variable : str
        Variable to extract (e.g., 'prec', 'tmax', 'tmin')
    months_filter : list, optional
        List of months to include (1-12)
    anomalies : bool
        Whether to calculate anomalies
    normalization : bool
        Whether to normalize by standard deviation
    
    Returns:
    --------
    processed_data : DataFrame
        Processed meteorological data
    """
    df = meteo_df.copy()
    
    # Add datetime if not present
    if 'date_dt' not in df.columns:
        df['date_dt'] = pd.to_datetime(df['date'], format='%Y%m%d')
        df['year'] = df['date_dt'].dt.year
        df['month'] = df['date_dt'].dt.month
        df['doy'] = df['date_dt'].dt.dayofyear
    
    # Filter by months
    if months_filter is not None:
        df = df[df['month'].isin(months_filter)]
    
    # Calculate anomalies
    if anomalies:
        # Group by day of year and calculate anomalies
        def calc_anom(group):
            group[variable] = group[variable] - group[variable].mean()
            return group
        df = df.groupby('doy', group_keys=False).apply(calc_anom)
    
    # Normalize
    if normalization:
        std = df[variable].std()
        if std > 0:
            df[variable] = df[variable] / std
    
    return df


def visualise_regime_characteristics(
    regime_analysis_df,
    variable_name='Variable',
    title='Regime Characteristics'
):
    """
    Visualize characteristics of weather regimes
    
    Parameters:
    -----------
    regime_analysis_df : DataFrame
        DataFrame with regime information and metrics
    variable_name : str
        Name of the variable being analyzed
    title : str
        Plot title
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Regime distribution
    regime_counts = regime_analysis_df['weather_regime'].value_counts().sort_index()
    ax1.bar(regime_counts.index, regime_counts.values, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Weather Regime')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'{title}: Regime Frequency')
    ax1.grid(alpha=0.3)
    
    # Average yield by regime
    if 'avg_zscore' in regime_analysis_df.columns:
        regime_yields = regime_analysis_df.groupby('weather_regime')['avg_zscore'].agg(['mean', 'std'])
        regime_yields['mean'].plot(
            kind='bar', 
            ax=ax2, 
            yerr=regime_yields['std'],
            color='coral',
            alpha=0.7,
            capsize=5
        )
        ax2.axhline(0, color='red', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Weather Regime')
        ax2.set_ylabel('Average Yield Z-score')
        ax2.set_title(f'{title}: Yield by Regime')
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
        ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_pca_variance(pca_results, title='PCA Explained Variance'):
    """
    Plot PCA explained variance
    
    Parameters:
    -----------
    pca_results : dict
        Results from PCA analysis
    title : str
        Plot title
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Individual variance
    ax1.bar(
        range(1, len(pca_results['explained_variance']) + 1),
        pca_results['explained_variance'],
        alpha=0.7,
        color='steelblue'
    )
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Variance Explained')
    ax1.set_title(f'{title}: Individual Components')
    ax1.grid(alpha=0.3)
    
    # Cumulative variance
    ax2.plot(
        range(1, len(pca_results['cumulative_variance']) + 1),
        pca_results['cumulative_variance'],
        marker='o',
        linewidth=2
    )
    ax2.axhline(0.90, color='r', linestyle='--', label='90%', alpha=0.5)
    ax2.axhline(0.95, color='g', linestyle='--', label='95%', alpha=0.5)
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Variance Explained')
    ax2.set_title(f'{title}: Cumulative')
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    return fig


def calculate_regime_statistics(regime_analysis_df):
    """
    Calculate comprehensive statistics for weather regimes
    
    Parameters:
    -----------
    regime_analysis_df : DataFrame
        DataFrame with weather regime and yield information
    
    Returns:
    --------
    stats_df : DataFrame
        Statistics for each regime
    """
    stats = []
    
    for regime in sorted(regime_analysis_df['weather_regime'].unique()):
        regime_data = regime_analysis_df[
            regime_analysis_df['weather_regime'] == regime
        ]
        
        if 'avg_zscore' in regime_data.columns:
            regime_stats = {
                'regime': regime,
                'n_years': len(regime_data),
                'mean_zscore': regime_data['avg_zscore'].mean(),
                'std_zscore': regime_data['avg_zscore'].std(),
                'min_zscore': regime_data['avg_zscore'].min(),
                'max_zscore': regime_data['avg_zscore'].max(),
            }
            
            # Add yield regime distribution if available
            if 'dominant_yield_regime' in regime_data.columns:
                yield_dist = regime_data['dominant_yield_regime'].value_counts()
                for yield_regime in ['low', 'normal', 'high']:
                    regime_stats[f'pct_{yield_regime}'] = (
                        yield_dist.get(yield_regime, 0) / len(regime_data) * 100
                    )
            
            stats.append(regime_stats)
    
    stats_df = pd.DataFrame(stats)
    return stats_df


def compare_regimes(regime_analysis1, regime_analysis2, var1_name='Var1', var2_name='Var2'):
    """
    Compare two different regime classifications (e.g., precipitation vs temperature)
    
    Parameters:
    -----------
    regime_analysis1 : DataFrame
        First regime analysis results
    regime_analysis2 : DataFrame
        Second regime analysis results
    var1_name : str
        Name of first variable
    var2_name : str
        Name of second variable
    
    Returns:
    --------
    comparison_df : DataFrame
        Cross-tabulation of regimes
    """
    # Merge the two analyses
    merged = regime_analysis1.merge(
        regime_analysis2,
        on='year',
        how='inner',
        suffixes=('_1', '_2')
    )
    
    # Create cross-tabulation
    crosstab = pd.crosstab(
        merged['weather_regime_1'],
        merged['weather_regime_2'],
        normalize='all'
    )
    crosstab.index.name = f'{var1_name} Regime'
    crosstab.columns.name = f'{var2_name} Regime'
    
    return crosstab, merged


if __name__ == '__main__':
    print("Cybench clustering functions module")
    print("Adapted from predictability_paper-main")
    print("\nAvailable functions:")
    print("  - reshape_data_for_clustering")
    print("  - calculate_regime_length")
    print("  - calculate_conditional_probability")
    print("  - eof_analysis")
    print("  - preprocess_cybench_meteo")
    print("  - visualise_regime_characteristics")
    print("  - calculate_regime_statistics")
    print("  - compare_regimes")
