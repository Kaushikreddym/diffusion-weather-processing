"""
Conditional Multimodal Variational Autoencoder (CCM-VAE) Model
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Lambda, Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K


def sampling(args):
    """
    Reparameterization trick for VAE
    """
    z_mean, z_log_var = args
    batch = K.shape(z_mean)[0]
    dim = K.int_shape(z_mean)[1]
    epsilon = K.random_normal(shape=(batch, dim), mean=0., stddev=1.)
    return z_mean + K.exp(0.5 * z_log_var) * epsilon


def build_encoder(original_dim, latent_dim, n_clusters, n_yield_classes,
                  hidden_dim_1=512, hidden_dim_2=256, hidden_dim_3=128):
    """
    Build the encoder network for CCM-VAE
    
    Parameters:
    -----------
    original_dim : int
        Dimension of input data
    latent_dim : int
        Dimension of latent space
    n_clusters : int
        Number of weather regime clusters
    n_yield_classes : int
        Number of yield regime classes
    hidden_dim_1, hidden_dim_2, hidden_dim_3 : int
        Hidden layer dimensions
    
    Returns:
    --------
    encoder : keras Model
        Encoder model with outputs: [z_mean, z_log_var, z, mu, c, pi, y_pred, cy]
    """
    # Inputs
    inputs_x = Input(shape=(original_dim,), name='encoder_input')
    dummy = Input(shape=(1,), name='dummy')
    
    # Encoder layers
    h1 = Dense(hidden_dim_1, activation='relu', name='encoder_h1')(inputs_x)
    h2 = Dense(hidden_dim_2, activation='relu', name='encoder_h2')(h1)
    h3 = Dense(hidden_dim_3, activation='relu', name='encoder_h3')(h2)
    
    # Cluster parameters (mixture components)
    mu_vector = Dense(n_clusters * latent_dim, name='mu_vector', use_bias=False)(dummy)
    mu = Lambda(lambda x: K.reshape(x, (-1, n_clusters, latent_dim)), name='mu')(mu_vector)
    
    # Cluster assignment probabilities
    pi = Dense(n_clusters, activation='softmax', name='pi')(dummy)
    c = Dense(n_clusters, activation='softmax', name='cluster_prob')(h3)
    
    # Latent distribution parameters
    z_mean = Dense(latent_dim, name='z_mean')(h3)
    z_log_var = Dense(latent_dim, name='z_log_var')(h3)
    
    # Yield prediction from encoder
    y_pred = Dense(n_yield_classes, activation='softmax', name='yield_pred')(h3)
    
    # Consistency between cluster and yield
    cy = Dense(n_clusters, activation='softmax', name='cluster_from_yield')(y_pred)
    
    # Sample latent variable
    z = Lambda(sampling, output_shape=(latent_dim,), name='z')([z_mean, z_log_var])
    
    # Build encoder model
    encoder = Model(
        [inputs_x, dummy],
        [z_mean, z_log_var, z, mu, c, pi, y_pred, cy],
        name='encoder'
    )
    
    return encoder


def build_decoder(latent_dim, original_dim,
                  hidden_dim_1=512, hidden_dim_2=256, hidden_dim_3=128):
    """
    Build the decoder network for CCM-VAE
    
    Parameters:
    -----------
    latent_dim : int
        Dimension of latent space
    original_dim : int
        Dimension of output data
    hidden_dim_1, hidden_dim_2, hidden_dim_3 : int
        Hidden layer dimensions (in reverse order)
    
    Returns:
    --------
    decoder : keras Model
        Decoder model
    """
    # Input
    latent_inputs = Input(shape=(latent_dim,), name='z_sampling')
    
    # Decoder layers (reverse of encoder)
    h1_dec = Dense(hidden_dim_3, activation='relu')(latent_inputs)
    h2_dec = Dense(hidden_dim_2, activation='relu')(h1_dec)
    h3_dec = Dense(hidden_dim_1, activation='relu')(h2_dec)
    outputs = Dense(original_dim, name='decoder_output')(h3_dec)
    
    # Build decoder model
    decoder = Model(latent_inputs, outputs, name='decoder')
    
    return decoder


class CCMVAEModel(tf.keras.Model):
    """
    Complete CCM-VAE model with custom training step
    """
    
    def __init__(self, encoder, decoder, original_dim, n_clusters, n_yield_classes, **kwargs):
        super().__init__(**kwargs)
        self.encoder_model = encoder
        self.decoder_model = decoder
        self.original_dim = original_dim
        self.n_clusters = n_clusters
        self.n_yield_classes = n_yield_classes
        
    def call(self, inputs):
        x, dummy, y = inputs
        # Get encoder outputs
        z_mean, z_log_var, z, mu, c, pi, y_pred, cy = self.encoder_model([x, dummy])
        # Decode
        x_recon = self.decoder_model(z)
        return x_recon
    
    def train_step(self, data):
        # Handle different data formats
        if isinstance(data, tuple) and len(data) == 2:
            x_data, _ = data
        elif isinstance(data, tuple) and len(data) == 1:
            x_data = data[0]
        else:
            x_data = data
        x, dummy, y_true = x_data
        
        with tf.GradientTape() as tape:
            # Forward pass
            z_mean, z_log_var, z, mu, c, pi, y_pred, cy = self.encoder_model([x, dummy], training=True)
            x_recon = self.decoder_model(z, training=True)
            
            # Compute losses
            # Reconstruction loss
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(tf.square(x - x_recon), axis=-1)
            ) * self.original_dim
            
            # Cluster-yield consistency loss
            consistency_loss = tf.reduce_mean(
                -tf.reduce_sum(c * tf.math.log(cy + 1e-10), axis=-1)
            )
            
            # Yield prediction loss
            yield_loss = tf.reduce_mean(
                -tf.reduce_sum(y_true * tf.math.log(y_pred + 1e-10), axis=-1) +
                -tf.reduce_sum(y_pred * tf.math.log(y_pred + 1e-10), axis=-1)
            ) * self.n_yield_classes
            
            # KL divergence for mixture of Gaussians
            kl_loss_all = 0
            for i in range(self.n_clusters):
                mu_i = mu[:, i, :]
                kl_loss = 1 + z_log_var - tf.square(z_mean - mu_i) - tf.exp(z_log_var)
                kl_loss = tf.reduce_sum(kl_loss, axis=-1) * c[:, i]
                kl_loss = -0.5 * kl_loss
                kl_loss_all = kl_loss_all + kl_loss
            
            # KL divergence for categorical
            kl_cat_all = 0
            for i in range(self.n_clusters):
                mc = tf.reduce_mean(c[:, i])
                mpi = tf.reduce_mean(pi[:, i])
                kl_cat = mc * tf.math.log(mc + 1e-10) - mc * tf.math.log(mpi + 1e-10)
                kl_cat_all = kl_cat_all + kl_cat
            
            # Dirichlet prior
            dir_prior_all = 0
            for i in range(self.n_clusters):
                dir_prior = -tf.math.log(pi[:, i] + 1e-10) * 0.5
                dir_prior_all = dir_prior_all + dir_prior
            
            # Total loss
            total_loss = (
                reconstruction_loss + 
                consistency_loss + 
                yield_loss + 
                tf.reduce_mean(kl_loss_all) + 
                kl_cat_all + 
                tf.reduce_mean(dir_prior_all)
            )
        
        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)
        
        # Update weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))
        
        # Return metrics
        return {'loss': total_loss, 'recon_loss': reconstruction_loss}
    
    def test_step(self, data):
        # Handle different data formats
        if isinstance(data, tuple) and len(data) == 2:
            x_data, _ = data
        elif isinstance(data, tuple) and len(data) == 1:
            x_data = data[0]
        else:
            x_data = data
        x, dummy, y_true = x_data
        
        # Forward pass
        z_mean, z_log_var, z, mu, c, pi, y_pred, cy = self.encoder_model([x, dummy], training=False)
        x_recon = self.decoder_model(z, training=False)
        
        # Compute losses (same as train_step)
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(tf.square(x - x_recon), axis=-1)
        ) * self.original_dim
        
        consistency_loss = tf.reduce_mean(
            -tf.reduce_sum(c * tf.math.log(cy + 1e-10), axis=-1)
        )
        
        yield_loss = tf.reduce_mean(
            -tf.reduce_sum(y_true * tf.math.log(y_pred + 1e-10), axis=-1) +
            -tf.reduce_sum(y_pred * tf.math.log(y_pred + 1e-10), axis=-1)
        ) * self.n_yield_classes
        
        kl_loss_all = 0
        for i in range(self.n_clusters):
            mu_i = mu[:, i, :]
            kl_loss = 1 + z_log_var - tf.square(z_mean - mu_i) - tf.exp(z_log_var)
            kl_loss = tf.reduce_sum(kl_loss, axis=-1) * c[:, i]
            kl_loss = -0.5 * kl_loss
            kl_loss_all = kl_loss_all + kl_loss
        
        kl_cat_all = 0
        for i in range(self.n_clusters):
            mc = tf.reduce_mean(c[:, i])
            mpi = tf.reduce_mean(pi[:, i])
            kl_cat = mc * tf.math.log(mc + 1e-10) - mc * tf.math.log(mpi + 1e-10)
            kl_cat_all = kl_cat_all + kl_cat
        
        dir_prior_all = 0
        for i in range(self.n_clusters):
            dir_prior = -tf.math.log(pi[:, i] + 1e-10) * 0.5
            dir_prior_all = dir_prior_all + dir_prior
        
        total_loss = (
            reconstruction_loss + 
            consistency_loss + 
            yield_loss + 
            tf.reduce_mean(kl_loss_all) + 
            kl_cat_all + 
            tf.reduce_mean(dir_prior_all)
        )
        
        return {'loss': total_loss, 'recon_loss': reconstruction_loss}


def build_cmmvae(original_dim, latent_dim=20, n_clusters=5, n_yield_classes=3,
                 hidden_dim_1=512, hidden_dim_2=256, hidden_dim_3=128):
    """
    Build complete CCM-VAE model
    
    Parameters:
    -----------
    original_dim : int
        Dimension of input data
    latent_dim : int
        Dimension of latent space
    n_clusters : int
        Number of weather regime clusters
    n_yield_classes : int
        Number of yield regime classes
    hidden_dim_1, hidden_dim_2, hidden_dim_3 : int
        Hidden layer dimensions
    
    Returns:
    --------
    vae : CCMVAEModel
        Complete CCM-VAE model
    encoder : keras Model
        Encoder model
    decoder : keras Model
        Decoder model
    """
    # Build encoder and decoder
    encoder = build_encoder(
        original_dim, latent_dim, n_clusters, n_yield_classes,
        hidden_dim_1, hidden_dim_2, hidden_dim_3
    )
    
    decoder = build_decoder(
        latent_dim, original_dim,
        hidden_dim_1, hidden_dim_2, hidden_dim_3
    )
    
    # Create complete model
    vae = CCMVAEModel(encoder, decoder, original_dim, n_clusters, n_yield_classes)
    vae.compile(optimizer='adam')
    
    return vae, encoder, decoder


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
