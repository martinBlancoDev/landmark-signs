# LandmarkSigns

**How many signers does a low-resource sign language need?** Landmark-only, browser-ready isolated sign recognition
for Río de la Plata sign languages: Uruguayan Sign Language (LSU, dataset LSU-DS) and Argentinian Sign Language (LSA, dataset LSA64).

> Work in progress. Results, figures and the demo GIF are added as the experiments finish; no number appears
> here until it comes out of `results/*.csv`.

## Data
No data is included in this repository. LSU-DS (Stassi et al., ICPRAM 2022) is distributed under a restricted-use
license by its authors; LSA64 (Ronchetti et al.) is available for non-commercial use with citation. See
`docs/lsu_license_notes.md`. Data paths are set in `configs/paths.yaml`.

## Setup
```bash
uv sync            # Python 3.11, CPU PyTorch, MediaPipe
uv run pytest
```

## License
Code: MIT (see `LICENSE`). The license does not cover the datasets, derived landmarks or trained models.
