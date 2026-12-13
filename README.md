# LandmarkSigns

**How many signers does a low-resource sign language need?** Landmark-only, browser-ready isolated sign recognition
for Río de la Plata sign languages: Uruguayan Sign Language (LSU, dataset LSU-DS) and Argentinian Sign Language (LSA, dataset LSA64).

> Work in progress. Results, figures and the demo GIF are added as the experiments finish; no number appears
> here until it comes out of `results/*.csv`.

## Data
No data, derived landmarks or LSU-DS-trained models are included in this repository. Data paths are set in
`configs/paths.yaml`.

- **LSU-DS**: A. E. Stassi et al., "LSU-DS: An Uruguayan Sign Language Public Dataset for Automatic Recognition",
  ICPRAM 2022, pp. 697-705, [doi:10.5220/0010894200003122](https://doi.org/10.5220/0010894200003122).
  Used under the [LSU Dataset Restricted Use License](https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5English.pdf)
  ([dataset page](https://iie.fing.edu.uy/proyectos/lsu-ds/)). See `docs/lsu_license_notes.md`.
- **LSA64**: F. Ronchetti et al., "LSA64: An Argentinian Sign Language Dataset", CACIC 2016
  ([dataset page](https://facundoq.github.io/datasets/lsa64/)); non-commercial use with citation. See `docs/lsa64_notes.md`.

## Setup
```bash
uv sync            # Python 3.11, CPU PyTorch, MediaPipe
uv run pytest
```

## License
Code: MIT (see `LICENSE`). The license does not cover the datasets, derived landmarks or trained models.
