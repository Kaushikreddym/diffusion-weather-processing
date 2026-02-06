# AI Agent Instructions for Diffusion Weather Prediction Output Processing

## Project Overview
This codebase processes and analyzes outputs from diffusion-based weather prediction models. The primary focus is comparing ensemble weather predictions against observational data (ERA5, GHCN) and analyzing atmospheric patterns using machine learning techniques.

## Core Architecture
- **Data Pipeline**: ERA5 weather model outputs → Diffusion model predictions → Validation against observations
- **Storage**: Large NetCDF files on HPC filesystem (`/beegfs/`) with hierarchical groups (input/prediction/truth)
- **Processing**: Dask-based lazy loading for handling ~26 years of daily weather data (1999-2024)
- **Analysis**: PCA, CMMVAE, and clustering techniques for atmospheric pattern recognition

## Key Data Structures

### Primary Datasets
All NetCDF files follow the pattern: `era5mswx_corrdiff_fulldomain_{year}.nc`
```
├── input/      # Initial conditions
├── prediction/ # Model ensemble predictions (8 members)
└── truth/      # ERA5 ground truth
```

### Standard Variables
- **tas**: Temperature (K → °C conversion required)
- **pr**: Precipitation (mm/day)
- **tasmax/tasmin**: Daily temperature extremes
- **lat/lon**: Coordinates (time-varying grids)

### Standard Workflow Pattern
```python
# 1. Initialize Dask cluster (24 workers, 2 threads each)
cluster = LocalCluster(n_workers=24, threads_per_worker=2, memory_limit='8GB')

# 2. Load with chunking for lazy evaluation
xr.open_dataset(filepath, group='prediction', chunks={'time': 10})

# 3. Process ensemble mean for analysis
pred_mean = prediction_ds.mean(dim='ensemble')
```

## Critical Project Patterns

### Model Comparison Structure
Each analysis notebook follows this pattern:
1. **Data Loading**: Multi-year concatenation with Dask chunking
2. **Spatial Extraction**: k-d tree nearest neighbor for station locations
3. **Temporal Alignment**: DateTime coordinate normalization required
4. **Statistical Analysis**: ACC, SSIM, and custom skill metrics

### Machine Learning Components
- **CMMVAE Models**: Located in `cmmvae/` and `cmmvae_spatial/` subdirectories
- **Clustering**: Weather regime identification using K-means on PCA-reduced data
- **Pattern Analysis**: Composite analysis of extreme weather events

### HPC-Specific Patterns
```python
# Always use absolute paths for cluster environments
fpath = "/beegfs/muduchuru/codes/physicsnemo/examples/weather/corrdiff/"

# GHCN observational data integration
ghcn_path = "/data01/FDS/muduchuru/Atmos/GHCN/"

# Output directories with forced creation
output_dir.mkdir(exist_ok=True, parents=True)
```

## Essential Workflows

### Memory Management
- Use `.compute()` sparingly - only when final results needed
- Chunk sizes: `{'time': 10}` for daily data loading
- Monitor Dask dashboard at printed URL for performance

### Coordinate Handling
```python
# Critical: Convert time coordinates before nearest-neighbor operations
ds_model = ds_model.assign_coords(time=pd.to_datetime(ds_model.time.values))

# Spatial indexing pattern for station extraction
y_indices, x_indices = np.unravel_index(nearest_indices, model_lat.shape)
```

### Error Handling Patterns
- File existence checks with try/except for missing years
- NaN filtering for incomplete observational data (80% threshold)
- Mask validation for land/ocean boundaries

## Integration Points

### External Dependencies
- **Cartopy**: For geospatial plotting (always include coastlines)
- **sklearn**: PCA/clustering (use StandardScaler for weather data)
- **scipy**: k-d tree for spatial nearest neighbor search

### Data Quality Workflows
- GHCN station filtering by spatial domain and temporal coverage
- Data availability analysis (percentage finite values per station/variable)
- Ensemble statistics validation before analysis

## Development Guidelines

### File Organization
- Analysis notebooks in root directory
- Model implementations in subdirectories (`cmmvae/`, `pca/`)
- Shared functions in `*_functions.py` files
- Reference implementations in `predictability_paper-main/`

### Plotting Conventions
- Always use `projection=ccrs.PlateCarree()` for geographic data
- Include domain boundaries as blue boxes in spatial plots
- Color schemes: `RdYlBu_r` for temperature, `YlGnBu` for precipitation
- Save plots as high-DPI PNG: `plt.savefig(filename, dpi=150, bbox_inches='tight')`

### Performance Patterns
- Use `.isel()` instead of `.sel()` for integer indexing when possible
- Batch station processing in chunks of 10 for progress reporting
- Convert coordinates to arrays before k-d tree operations

## Quick Start Commands
```bash
# Typical analysis session
cd /beegfs/muduchuru/codes/diffusion_output_processing
# Open any notebook - they're self-contained but follow similar patterns
# Dask cluster initialization is always the second cell
```