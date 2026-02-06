"""
PCA + K-means Clustering Model
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, mean_squared_error


def perform_pca_kmeans(X, n_components=10, n_clusters=5, random_state=42):
    """
    Perform PCA followed by K-means clustering
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, n_features)
        Input data matrix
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
        - X_scaled: Standardized input data
        - explained_variance: Explained variance ratio per component
        - cumulative_variance: Cumulative explained variance
        - kmeans: KMeans object
        - labels: Cluster labels
        - centroids: Cluster centroids in PCA space
        - X_reconstructed: Reconstructed data in original space
        - X_reconstructed_scaled: Reconstructed data in standardized space
        - mse: Reconstruction MSE (normalized)
        - mse_original: Reconstruction MSE (original scale)
        - silhouette_score: Clustering quality metric
        - n_components: Number of components used
        - n_clusters: Number of clusters used
    """
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    
    # K-means
    kmeans = KMeans(n_clusters=n_clusters, n_init=50, random_state=random_state)
    labels = kmeans.fit_predict(X_pca)
    
    # Reconstruction (in standardized space for fair comparison)
    X_reconstructed_scaled = pca.inverse_transform(X_pca)
    X_reconstructed = scaler.inverse_transform(X_reconstructed_scaled)
    
    # Calculate metrics on standardized scale (normalized MSE)
    mse_normalized = mean_squared_error(X_scaled, X_reconstructed_scaled)
    # Also compute on original scale for reference
    mse_original = mean_squared_error(X, X_reconstructed)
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
        'X_reconstructed': X_reconstructed,
        'X_reconstructed_scaled': X_reconstructed_scaled,
        'mse': mse_normalized,
        'mse_original': mse_original,
        'silhouette_score': sil_score,
        'n_components': n_components,
        'n_clusters': n_clusters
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
