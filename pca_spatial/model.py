"""
PCA + K-means Clustering for Spatial (Gridded) Data
Handles lat-lon-time data from diffusion downscaling
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, mean_squared_error


def prepare_spatial_data_for_pca(data, mask=None):
    """
    Prepare gridded spatial data for PCA analysis
    
    Parameters:
    -----------
    data : array-like, shape (n_samples, lat, lon) or (n_samples, channels, lat, lon)
        Spatial data where each sample is a 2D grid or multi-channel grid
    mask : array-like, shape (lat, lon), optional
        Boolean mask indicating valid grid points
    
    Returns:
    --------
    X_flat : array, shape (n_samples, n_features)
        Flattened spatial data ready for PCA
    original_shape : tuple
        Original spatial dimensions for reconstruction
    valid_indices : array
        Indices of valid grid points if mask is provided
    """
    if len(data.shape) == 3:
        # Shape: (n_samples, lat, lon)
        n_samples, lat, lon = data.shape
        n_channels = 1
        data_reshaped = data.reshape(n_samples, 1, lat, lon)
    elif len(data.shape) == 4:
        # Shape: (n_samples, channels, lat, lon)
        n_samples, n_channels, lat, lon = data.shape
        data_reshaped = data
    else:
        raise ValueError(f"Expected 3D or 4D data, got shape {data.shape}")
    
    # Flatten spatial dimensions: (n_samples, channels * lat * lon)
    X_flat = data_reshaped.reshape(n_samples, -1)
    
    # Apply mask if provided
    if mask is not None:
        # Repeat mask for each channel
        mask_flat = np.tile(mask.flatten(), n_channels)
        valid_indices = np.where(mask_flat)[0]
        X_flat = X_flat[:, valid_indices]
    else:
        valid_indices = None
    
    original_shape = (n_channels, lat, lon)
    
    return X_flat, original_shape, valid_indices


def reconstruct_spatial_from_flat(X_flat, original_shape, valid_indices=None, mask=None):
    """
    Reconstruct spatial data from flattened PCA representation
    
    Parameters:
    -----------
    X_flat : array, shape (n_samples, n_features)
        Flattened data
    original_shape : tuple (n_channels, lat, lon)
        Original spatial dimensions
    valid_indices : array, optional
        Indices of valid grid points
    mask : array, shape (lat, lon), optional
        Boolean mask for valid grid points
    
    Returns:
    --------
    X_spatial : array, shape (n_samples, n_channels, lat, lon)
        Reconstructed spatial data
    """
    n_samples = X_flat.shape[0]
    n_channels, lat, lon = original_shape
    
    if valid_indices is not None and mask is not None:
        # Need to expand back to full grid
        X_full = np.zeros((n_samples, n_channels * lat * lon))
        mask_flat = np.tile(mask.flatten(), n_channels)
        X_full[:, valid_indices] = X_flat
        # Set masked values to NaN
        X_full[:, ~mask_flat] = np.nan
        X_spatial = X_full.reshape(n_samples, n_channels, lat, lon)
    else:
        X_spatial = X_flat.reshape(n_samples, n_channels, lat, lon)
    
    if n_channels == 1:
        X_spatial = X_spatial.squeeze(1)  # Remove channel dimension
    
    return X_spatial


def perform_pca_kmeans_spatial(data, mask=None, n_components=10, n_clusters=5, random_state=42):
    """
    Perform PCA followed by K-means clustering on spatial gridded data
    
    Parameters:
    -----------
    data : array-like, shape (n_samples, lat, lon) or (n_samples, channels, lat, lon)
        Spatial data (e.g., temperature, precipitation fields)
    mask : array-like, shape (lat, lon), optional
        Boolean mask indicating valid grid points (e.g., land mask)
    n_components : int, default=10
        Number of principal components to retain
    n_clusters : int, default=5
        Number of clusters for K-means
    random_state : int, default=42
        Random state for reproducibility
    
    Returns:
    --------
    results : dict
        Dictionary containing:
        - scaler: StandardScaler object
        - pca: PCA object
        - X_pca: Transformed data in PCA space
        - X_scaled: Standardized input data (flattened)
        - explained_variance: Explained variance ratio per component
        - cumulative_variance: Cumulative explained variance
        - kmeans: KMeans object
        - labels: Cluster labels
        - centroids: Cluster centroids in PCA space
        - X_reconstructed_spatial: Reconstructed data in original spatial format
        - mse: Reconstruction MSE (normalized)
        - mse_original: Reconstruction MSE (original scale)
        - silhouette_score: Clustering quality metric
        - n_components: Number of components used
        - n_clusters: Number of clusters used
        - original_shape: Original spatial dimensions
        - valid_indices: Mask indices (if mask provided)
    """
    # Flatten spatial data
    X_flat, original_shape, valid_indices = prepare_spatial_data_for_pca(data, mask)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    
    # PCA
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    
    # K-means
    kmeans = KMeans(n_clusters=n_clusters, n_init=50, random_state=random_state)
    labels = kmeans.fit_predict(X_pca)
    
    # Reconstruction
    X_reconstructed_scaled = pca.inverse_transform(X_pca)
    X_reconstructed_flat = scaler.inverse_transform(X_reconstructed_scaled)
    X_reconstructed_spatial = reconstruct_spatial_from_flat(
        X_reconstructed_flat, original_shape, valid_indices, mask
    )
    
    # Calculate metrics on standardized scale
    mse_normalized = mean_squared_error(X_scaled, X_reconstructed_scaled)
    mse_original = mean_squared_error(X_flat, X_reconstructed_flat)
    sil_score = silhouette_score(X_pca, labels)
    
    return {
        'scaler': scaler,
        'pca': pca,
        'X_pca': X_pca,
        'X_scaled': X_scaled,
        'explained_variance': pca.explained_variance_ratio_,
        'cumulative_variance': np.cumsum(pca.explained_variance_ratio_),
        'kmeans': kmeans,
        'labels': labels,
        'centroids': kmeans.cluster_centers_,
        'X_reconstructed_spatial': X_reconstructed_spatial,
        'X_reconstructed_flat': X_reconstructed_flat,
        'X_reconstructed_scaled': X_reconstructed_scaled,
        'mse': mse_normalized,
        'mse_original': mse_original,
        'silhouette_score': sil_score,
        'n_components': n_components,
        'n_clusters': n_clusters,
        'original_shape': original_shape,
        'valid_indices': valid_indices
    }


def compute_tsne_embedding(X_pca, n_components=2, perplexity=30, random_state=42):
    """
    Compute t-SNE embedding of PCA space for visualization
    
    Parameters:
    -----------
    X_pca : array-like, shape (n_samples, n_pca_components)
        PCA-transformed data
    n_components : int, default=2
        Number of dimensions for t-SNE (2 or 3)
    perplexity : float, default=30
        t-SNE perplexity parameter (typical range: 5-50)
    random_state : int, default=42
        Random state for reproducibility
    
    Returns:
    --------
    embedding : array, shape (n_samples, n_components)
        t-SNE embedding
    """
    from sklearn.manifold import TSNE
    
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        n_iter=1000,
        verbose=0
    )
    
    embedding = tsne.fit_transform(X_pca)
    
    return embedding
