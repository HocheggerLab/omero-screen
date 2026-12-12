# Scripts

Utility scripts for the omero-screen project.

## download_sample_data.py

Downloads sample plate data from Zenodo for use in examples and testing.

### Activation

chmod +x ./scripts/download_sample_data.py
### Usage

```bash
# Download sample data (skips if already exists)
python scripts/download_sample_data.py

# Force re-download even if file exists
python scripts/download_sample_data.py --force

# Show help
python scripts/download_sample_data.py --help
```

### What it does

- Downloads `sample_plate_data.csv` from Zenodo (https://zenodo.org/records/16636600)
- Places the file in `packages/omero-screen-plots/examples/data/`
- Creates the data directory if it doesn't exist
- Shows download progress and file size information
- Skips download if file already exists (unless `--force` is used)

### File Details

- **Source**: Zenodo record 16636600
- **Size**: ~91.5 MB
- **Rows**: ~466k measurement records
- **Format**: CSV with single-cell measurements from OMERO Screen analysis

This sample data can be used with the plotting examples in `packages/omero-screen-plots/examples/` to demonstrate the visualization capabilities of the omero-screen-plots package.

## make_tracking_example.py

Writes the synthetic tracking example: three 24-frame timelapse images
(DAPI + GFP, 0.6 µm/px) of nuclei that move and divide, with ground-truth
tracks and label masks. Used to test `omero-screen --dataset ID --track`
and to score tracks against the truth. Seeded, so output is reproducible.

```bash
uv run python scripts/make_tracking_example.py /path/to/out
```
