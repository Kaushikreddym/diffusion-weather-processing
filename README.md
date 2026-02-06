# Diffusion Weather Prediction Output Processing

A collection of tools and notebooks for processing and analyzing outputs from diffusion-based weather prediction models, with a focus on comparing ensemble predictions against observational data.

## Overview

This repository contains code for:
- Processing ERA5 weather model outputs and diffusion model predictions
- Validation against observational data (ERA5, GHCN, MSWX)
- Atmospheric pattern analysis using machine learning techniques (PCA, CMMVAE, clustering)
- Bias Correction and Statistical Downscaling (BCSD) workflows
- Weather regime identification and extreme event analysis

## Repository Structure

```
├── bcsd/                              # Bias Correction Statistical Downscaling
│   └── bcsd.ipynb                    # Complete BCSD workflow notebook
├── cmmvae/                           # Conditional Multimodal Variational Autoencoder models
│   └── model.py
├── cmmvae_spatial/                   # Spatial CMMVAE models
│   └── model.py
├── pca/                              # Principal Component Analysis models
│   └── model.py
├── pca_spatial/                      # Spatial PCA models
│   └── model.py
├── predictability_paper-main/        # Reference implementations
│   ├── clustering_functions.py
│   ├── cmmvae_s2s.ipynb
│   ├── skill_evaluation_functions.py
│   └── ...
├── figures/                          # Generated plots and visualizations
│   ├── pr/                          # Precipitation plots by season
│   ├── tas/                         # Temperature plots by season
│   └── ...
├── atmospheric_patterns_cmmvae.ipynb # CMMVAE atmospheric pattern analysis
├── compare_to_obs_insitu.ipynb       # Model vs observation comparison
├── cybench_clustering_functions.py   # Clustering analysis functions
├── cybench_cmmvae_vs_pca.ipynb      # CMMVAE vs PCA comparison
├── cybench_predictability_analysis.ipynb # Predictability analysis
├── diffusion_spatial_patterns.ipynb  # Spatial pattern analysis
├── SRdiffusion.ipynb                 # Super-resolution diffusion models
├── ghcn_data_availability.csv        # GHCN station metadata
└── README.md                         # This file
```

## Key Notebooks

### Main Analysis Notebooks
- **`compare_to_obs_insitu.ipynb`** - Compare diffusion model predictions with in-situ observations
- **`atmospheric_patterns_cmmvae.ipynb`** - Analyze atmospheric patterns using CMMVAE
- **`diffusion_spatial_patterns.ipynb`** - Spatial pattern analysis of weather predictions
- **`cybench_predictability_analysis.ipynb`** - Weather predictability analysis

### Model Comparison & Evaluation
- **`cybench_cmmvae_vs_pca.ipynb`** - Compare CMMVAE and PCA for dimensionality reduction
- **`SRdiffusion.ipynb`** - Super-resolution techniques for weather data

### Bias Correction & Downscaling
- **`bcsd/bcsd.ipynb`** - Complete BCSD workflow from artificially coarsened ERA5 to MSWX resolution

## Data Structure

The code expects data organized as:
- **ERA5**: Daily files in format `E5sf12_1D_YYYY-MM-DD_<variable>.nc`
- **MSWX**: Daily files in format `YYYYDDD.nc` (day-of-year)
- **Diffusion outputs**: NetCDF files with `input/`, `prediction/`, and `truth/` groups

## Key Features

### Machine Learning Models
- **CMMVAE**: Conditional Multimodal Variational Autoencoder for atmospheric pattern recognition
- **PCA**: Principal Component Analysis for dimensionality reduction
- **Clustering**: Weather regime identification using K-means

### Statistical Methods
- **BCSD**: Bias Correction and Statistical Downscaling using climdata package
- **Skill Metrics**: ACC, SSIM, and custom evaluation metrics
- **Pattern Analysis**: Composite analysis of extreme weather events

### Data Processing
- **Dask Integration**: Lazy loading for handling large climate datasets (~26 years)
- **Spatial Analysis**: k-d tree nearest neighbor for station extraction
- **Temporal Alignment**: DateTime coordinate normalization

## Requirements

- Python 3.8+
- xarray, dask, numpy, pandas
- matplotlib, cartopy (for visualization)
- scikit-learn (for ML models)
- climdata (for BCSD)
- scipy (for spatial operations)

## Usage

1. Clone the repository
2. Install required dependencies
3. Adjust data paths in notebook configuration cells
4. Run notebooks in Jupyter/VS Code environment

## HPC Environment

Optimized for HPC clusters with:
- 24 Dask workers, 2 threads each, 8GB memory limit
- BeegFS parallel filesystem support
- NetCDF chunking strategies: `{'time': 10}` for daily data

## Data Sources

- **ERA5**: ECMWF reanalysis data
- **MSWX**: Multi-Source Weather (MSWX) observational dataset
- **GHCN**: Global Historical Climatology Network station data

## Citation

If you use this code in your research, please cite the relevant papers and datasets used in your analysis.

## License

[Add your preferred license here]

## Contact

[Add contact information]