"""
Conditional Multimodal Variational Autoencoder (CCM-VAE) for Spatial Data
Uses 2D CNN for processing gridded lat-lon data
PyTorch implementation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class SpatialWeatherDataset(Dataset):
    """Dataset for spatial weather data with optional conditioning"""
    
    def __init__(self, data, labels=None, mask=None):
        """
        Parameters:
        -----------
        data : array, shape (n_samples, channels, lat, lon)
            Spatial weather data
        labels : array or tensor, shape (n_samples,), optional
            Class labels for conditioning (e.g., yield regimes) as integers
        mask : array, shape (lat, lon), optional
            Boolean mask for valid grid points
        """
        # Handle data conversion
        if isinstance(data, torch.Tensor):
            self.data = data.float()
        else:
            self.data = torch.FloatTensor(data)
        
        # Handle labels conversion - keep as LongTensor for classification
        if labels is not None:
            if isinstance(labels, torch.Tensor):
                self.labels = labels.long()
            else:
                self.labels = torch.LongTensor(labels)
        else:
            self.labels = None
        
        # Handle mask conversion
        if mask is not None:
            if isinstance(mask, torch.Tensor):
                self.mask = mask.float()
            else:
                self.mask = torch.FloatTensor(mask)
        else:
            self.mask = None
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        if self.labels is not None:
            return self.data[idx], self.labels[idx]
        return self.data[idx]


class SpatialEncoder(nn.Module):
    """CNN-based encoder for spatial data"""
    
    def __init__(self, in_channels, latent_dim, n_clusters, n_classes, img_size=128):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        self.n_classes = n_classes
        self.img_size = img_size
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1)  # -> 64x64
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)  # -> 32x32
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)  # -> 16x16
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)  # -> 8x8
        self.bn4 = nn.BatchNorm2d(256)
        
        # Calculate flattened size
        self.flat_size = 256 * 8 * 8
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flat_size, 512)
        self.fc2 = nn.Linear(512, 256)
        
        # Latent distribution parameters
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        # Cluster parameters (mixture components)
        self.fc_mu_clusters = nn.Linear(1, n_clusters * latent_dim, bias=False)
        self.fc_pi = nn.Linear(1, n_clusters)
        self.fc_c = nn.Linear(256, n_clusters)
        
        # Conditioning: yield prediction
        self.fc_y = nn.Linear(256, n_classes)
        
        # Consistency: cluster from yield
        self.fc_cy = nn.Linear(n_classes, n_clusters)
        
    def forward(self, x, dummy):
        # CNN encoding
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))
        h = F.relu(self.bn4(self.conv4(h)))
        
        # Flatten
        h = h.view(h.size(0), -1)
        
        # Fully connected
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        
        # Latent parameters
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        # Cluster parameters
        mu_clusters_flat = self.fc_mu_clusters(dummy)
        mu_clusters = mu_clusters_flat.view(-1, self.n_clusters, self.latent_dim)
        pi = F.softmax(self.fc_pi(dummy), dim=1)
        c = F.softmax(self.fc_c(h), dim=1)
        
        # Yield prediction
        y_pred = F.softmax(self.fc_y(h), dim=1)
        
        # Cluster-yield consistency
        cy = F.softmax(self.fc_cy(y_pred), dim=1)
        
        # Reparameterization trick
        z = self.reparameterize(mu, logvar)
        
        return z, mu, logvar, mu_clusters, c, pi, y_pred, cy
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


class SpatialDecoder(nn.Module):
    """CNN-based decoder for spatial data"""
    
    def __init__(self, latent_dim, out_channels, img_size=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.out_channels = out_channels
        self.img_size = img_size
        
        # Fully connected to reshape
        self.fc1 = nn.Linear(latent_dim, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 256 * 8 * 8)
        
        # Deconvolutional layers
        self.deconv1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)  # -> 16x16
        self.bn1 = nn.BatchNorm2d(128)
        
        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)  # -> 32x32
        self.bn2 = nn.BatchNorm2d(64)
        
        self.deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)  # -> 64x64
        self.bn3 = nn.BatchNorm2d(32)
        
        self.deconv4 = nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1)  # -> 128x128
        
    def forward(self, z):
        # Fully connected
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        
        # Reshape
        h = h.view(h.size(0), 256, 8, 8)
        
        # Deconvolutional layers
        h = F.relu(self.bn1(self.deconv1(h)))
        h = F.relu(self.bn2(self.deconv2(h)))
        h = F.relu(self.bn3(self.deconv3(h)))
        x_recon = self.deconv4(h)
        
        return x_recon


class SpatialCCMVAE(nn.Module):
    """Complete spatial CCM-VAE model"""
    
    def __init__(self, in_channels, latent_dim, n_clusters, n_classes, img_size=128, reconstruction_loss_factor=0.5):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        self.n_classes = n_classes
        self.img_size = img_size
        self.reconstruction_loss_factor = reconstruction_loss_factor
        
        self.encoder = SpatialEncoder(in_channels, latent_dim, n_clusters, n_classes, img_size)
        self.decoder = SpatialDecoder(latent_dim, in_channels, img_size)
        
    def forward(self, x, dummy, y_true=None):
        z, mu, logvar, mu_clusters, c, pi, y_pred, cy = self.encoder(x, dummy)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar, mu_clusters, c, pi, y_pred, cy, z
    
    def loss_function(self, x, x_recon, mu, logvar, mu_clusters, c, pi, y_pred, cy, y_true, mask=None):
        """
        Compute CCM-VAE loss with spatial masking support
        """
        batch_size = x.size(0)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
            x_masked = x * mask
            x_recon_masked = x_recon * mask
            n_valid = mask.sum()
        else:
            x_masked = x
            x_recon_masked = x_recon
            n_valid = x.numel() / batch_size
        
        # Reconstruction loss (MSE over valid pixels)
        # Apply reconstruction loss factor (following reference paper)
        recon_loss = F.mse_loss(x_recon_masked, x_masked, reduction='sum') / batch_size
        recon_loss = recon_loss * self.reconstruction_loss_factor
        
        # KL divergence for mixture of Gaussians
        kl_loss = torch.zeros(batch_size).to(x.device)
        for i in range(self.n_clusters):
            mu_i = mu_clusters[:, i, :]
            kl_i = -0.5 * torch.sum(1 + logvar - (mu - mu_i).pow(2) - logvar.exp(), dim=1)
            kl_loss += c[:, i] * kl_i
        kl_loss = kl_loss.mean()
        
        # KL divergence for categorical (cluster assignment)
        kl_cat = torch.sum(c * (torch.log(c + 1e-10) - torch.log(pi + 1e-10)))
        
        # Dirichlet prior
        dir_prior = -torch.sum(torch.log(pi + 1e-10)) * 0.5
        
        # Cluster-yield consistency loss
        consistency_loss = -torch.sum(c * torch.log(cy + 1e-10))
        
        # Yield prediction loss (cross-entropy + entropy)
        if y_true is not None:
            yield_loss = -torch.sum(y_true * torch.log(y_pred + 1e-10))
            yield_loss += -torch.sum(y_pred * torch.log(y_pred + 1e-10))  # Entropy regularization
        else:
            yield_loss = torch.tensor(0.0).to(x.device)
        
        # Total loss
        total_loss = recon_loss + kl_loss + kl_cat + dir_prior + consistency_loss + yield_loss
        
        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss,
            'kl_loss': kl_loss,
            'kl_cat': kl_cat,
            'dir_prior': dir_prior,
            'consistency_loss': consistency_loss,
            'yield_loss': yield_loss
        }


def train_spatial_cmmvae(model, train_loader, val_loader, n_epochs, device, lr=1e-3, mask=None):
    """
    Train the spatial CCM-VAE model
    
    Parameters:
    -----------
    model : SpatialCCMVAE
        The model to train
    train_loader : DataLoader
        Training data loader
    val_loader : DataLoader
        Validation data loader
    n_epochs : int
        Number of training epochs
    device : torch.device
        Device to train on
    lr : float
        Learning rate
    mask : torch.Tensor, optional
        Spatial mask for valid grid points
    
    Returns:
    --------
    history : dict
        Training history with losses
    """
    model = model.to(device)
    if mask is not None:
        mask = mask.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_recon_loss': [],
        'val_recon_loss': []
    }
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss = 0
        train_recon_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            if len(batch) == 2:
                x, y = batch
                x, y = x.to(device), y.to(device)
                # Convert class indices to one-hot encoding
                y_onehot = F.one_hot(y, num_classes=model.n_classes).float()
            else:
                x = batch.to(device)
                y_onehot = None
            
            # Create dummy input
            dummy = torch.ones(x.size(0), 1).to(device)
            
            # Forward pass
            x_recon, mu, logvar, mu_clusters, c, pi, y_pred, cy, z = model(x, dummy, y_onehot)
            
            # Compute loss
            losses = model.loss_function(x, x_recon, mu, logvar, mu_clusters, c, pi, y_pred, cy, y_onehot, mask)
            
            # Backward pass
            optimizer.zero_grad()
            losses['total_loss'].backward()
            optimizer.step()
            
            train_loss += losses['total_loss'].item()
            train_recon_loss += losses['recon_loss'].item()
        
        train_loss /= len(train_loader)
        train_recon_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        val_recon_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 2:
                    x, y = batch
                    x, y = x.to(device), y.to(device)
                    # Convert class indices to one-hot encoding
                    y_onehot = F.one_hot(y, num_classes=model.n_classes).float()
                else:
                    x = batch.to(device)
                    y_onehot = None
                
                dummy = torch.ones(x.size(0), 1).to(device)
                x_recon, mu, logvar, mu_clusters, c, pi, y_pred, cy, z = model(x, dummy, y_onehot)
                losses = model.loss_function(x, x_recon, mu, logvar, mu_clusters, c, pi, y_pred, cy, y_onehot, mask)
                
                val_loss += losses['total_loss'].item()
                val_recon_loss += losses['recon_loss'].item()
        
        val_loss /= len(val_loader)
        val_recon_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_recon_loss'].append(train_recon_loss)
        history['val_recon_loss'].append(val_recon_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{n_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
    
    return history


def compute_tsne_embedding(latent_z, n_components=2, perplexity=30, random_state=42):
    """
    Compute t-SNE embedding of latent space for visualization
    
    Parameters:
    -----------
    latent_z : array-like, shape (n_samples, latent_dim)
        Latent space representations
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
    
    embedding = tsne.fit_transform(latent_z)
    
    return embedding
