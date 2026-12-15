# Spectral SEDs and FastNN BC Models

:::{warning}
**Provisional hosting and calibration status.** The open R = 2000 spectral emulators, lightweight `FastNN` models (`nn_*.h5`), filter files (`filters_v1.h5`, `spherex_filters_v1.h5`), and empirical calibrations for `open_stitch_r2000` (with PARSEC v2.0 and MIST v2.5) are hosted provisionally on Zenodo (`10.5281/zenodo.25234171`, downloaded individually via `fetch_nns`, `fetch_filters`, `fetch_calibrations`, and `fetch_offsets`); URLs and DOIs may later be aligned with Harvard Dataverse mirrors. `c3k_v1.3` remains local-only pending redistribution confirmation. Uncalibrated pairs warn and apply no empirical track corrections.
:::

{class}`~brutus.core.neural_nets.FastNNPredictor` predicts bolometric corrections with one lightweight 3-layer sigmoid network per filter, so its passbands, zero points, and extinction law are fixed at training time. {class}`~brutus.core.spectral.SpectralPredictor` emulates the R = 2000 stellar surface spectrum, reddens it with any extinction law, and integrates it through any filter transmission curve. Both share the `FastNNPredictor` interface and plug into `StarEvolTrack`, `StellarPop`, and `GridGenerator`:

```python
from brutus.core import EEPTracks, StarEvolTrack
from brutus.core.grid_generation import GridGenerator
from brutus.core.neural_nets import FastNNPredictor
from brutus.core.spectral import SpectralPredictor

# Full spectral SED predictor (defaults to open_stitch_r2000, 2300 - 55000 K)
spec = SpectralPredictor(filters=["PS_g", "PS_r", "Roman_F146", "WISE_W1"])
star = StarEvolTrack(EEPTracks(), predictor=spec)
sed, params, params2 = star.get_seds(mini=1.0, eep=350, feh=0.0, av=0.1, rv=3.3)

# Lightweight single-passband FastNN BC network (fast drop-in for cluster MCMC)
fast = FastNNPredictor(filters=["PS_g", "PS_r", "Roman_F146", "WISE_W1"], nnfile="open_stitch")
gen = GridGenerator(EEPTracks(), predictor=fast)
```

To build a custom `StarGrid` and fit stars end-to-end with `BruteForce` using `SpectralPredictor` (for example across Gaia DR3, LSST, 2MASS, and Roman):

```python
from brutus.analysis import BruteForce
from brutus.core import EEPTracks, GridGenerator, StarGrid
from brutus.core.spectral import SpectralPredictor
from brutus.data import load_models

bands = ["Gaia_G_DR3", "Gaia_BP_DR3", "Gaia_RP_DR3", "LSST_g", "LSST_r", "2MASS_Ks", "Roman_F146"]
gen = GridGenerator(EEPTracks("PARSEC"), predictor=SpectralPredictor(filters=bands))
gen.make_grid(output_file="grid_parsec_spectral.h5")

models, labels, label_mask = load_models("grid_parsec_spectral.h5", filters=bands)
bf = BruteForce(StarGrid(models, labels, label_mask, filters=bands))
```

## Defaults and opt-in downloads

Users do not need to download all atmosphere grids:

- **Default `SpectralPredictor()`** uses **`open_stitch_r2000`** (29.6 MB) plus `filters_v1.h5` (0.87 MB), a single-file 100% open-source composite covering 2300 to 55000 K and $[\alpha/{\rm Fe}] \in [-0.2, +0.6]$ across the full H-R diagram. By default `apply_cal=True` loads the bolometrically conserved PARSEC v2.0 pre-passband spectral calibration (`cal_parsec_v2.0_open_stitch_r2000.h5`) when present; pass `apply_cal=False` for raw uncalibrated spectra, or `calfile="mist_v2.5_open_stitch_r2000"` (or a file path) to select another calibration. Individual atmosphere grids (`bosz2024_r2000`, `phoenix_newera_r2000`, `tlusty_ob_r2000`, etc.) are optional and selected by name.
- **Default lightweight `FastNNPredictor()`** uses `c3k` (`nn_c3k.h5`, 0.25 MB via `fetch_nns()`), calibrated with MIST v1.2. For 88 filters and Gordon et al. (2023) extinction in fast cluster MCMC loops, download a single lightweight `nn_<grid>.h5` (0.58 MB), such as `open_stitch` or `bosz2024`.
- Printing any predictor (`repr(pred)`), checking `pred.sed_model`, or initializing with `verbose=True` shows which atmosphere grid is active.

## Available atmosphere grids

Each atmosphere grid is shipped in two matched forms: a full R = 2000 `SpectralPredictor` emulator (`<grid>_r2000.h5`, Planck blackbody baseline + physics features, ~34 MB) and a lightweight `FastNN` BC network (`nn_<grid>.h5`, `H = 24`, Gordon et al. 2023 extinction across $A_V \in [0, 6]$, $R_V \in [2.3, 5.6]$, ~0.58 MB).

| Grid | `FastNN` (`nnfile=`) | `SpectralPredictor` (`modelfile=`) | $T_{\rm eff}$ [K] | $\log g$ | [Fe/H] | [α/Fe] | Filters |
|---|---|---|---|---|---|---|---|
| BOSZ 2024 (Mészáros+ 2024) | `bosz2024` | `bosz2024_r2000` | 2800 – 16000 | −0.5 – 5.5 | −2.5 – +0.75 | −0.25 – +0.50 | 88 |
| MARCS (BOSZ cool half) | `marcs_bosz` | `marcs_bosz_r2000` | 2800 – 8000 | −0.5 – 5.5 | −2.5 – +0.75 | −0.25 – +0.50 | 88 |
| ATLAS9 (BOSZ hot half) | `atlas9_bosz` | `atlas9_bosz_r2000` | 7500 – 16000 | 2.0 – 5.0 | −2.5 – +0.75 | −0.25 – +0.50 | 88 |
| ATLAS9 ODFNEW (CK03) | `atlas9_ck03` | `atlas9_ck03_r2000` | 3500 – 50000 | 0.0 – 5.0 | −2.5 – +0.50 | 0 | 88 |
| PHOENIX NewEra V3 | `phoenix_newera` | `phoenix_newera_r2000` | 2300 – 12000 | 0.0 – 6.0 | −4.0 – +0.50 | −0.2 – +1.2 | 84 (≥ 2560 Å) |
| TLUSTY OSTAR+BSTAR (NLTE) | `tlusty_ob` | `tlusty_ob_r2000` | 15000 – 55000 | 1.8 – 4.8 | −1.0 – +0.30 | 0 | 88 |
| Open composite (`open_stitch`) | `open_stitch` | `open_stitch_r2000` | 2300 – 55000 | −0.5 – 6.0 | −4.0 – +0.75 | −0.2 – +0.6 | 88 |
| C3K v1.3 | `c3k_v1.3` | `c3k_v1.3_r2000` | 2500 – 50000 | −1.0 – 5.5 | −4.0 – +1.50 | −0.2 – +0.6 | 88 |

`SpectralPredictor(modelfile=[...])` also accepts a list of emulators and assigns each star to the first emulator whose training lattice covers it, returning NaN outside every emulator's domain (no extrapolation or fallback). For batches with many distinct $(A_V, R_V)$ values, `use_pregrid=True` (default) accelerates passband integration by ~6–10× via cubic Hermite/Lagrange interpolation in $(A_V, 1/R_V)$ at sub-mmag accuracy; set `use_pregrid=False` for exact pixel-by-pixel reddening.

## Filters, zero points, and extinction

`brutus.data.filters.ALL_FILTERS` (88 filters) holds `FILTERS` plus `galex`, `gaia_dr3`, `lsst`, `euclid`, `roman`, `irac`, `miri`, `hst`, and `nircam`. Their transmission curves (from the SVO Filter Profile Service) and the CALSPEC Vega spectrum (`alpha_lyr_stis_011`) live in `filters_v1.h5` ({func}`~brutus.data.load_filters`, {func}`~brutus.data.load_vega`). The 102 NASA/IPAC SPHEREx LVF channels (`brutus.data.filters.spherex`, 0.75 to 5.0 µm) live in `spherex_filters_v1.h5` ({func}`~brutus.data.load_spherex_filters`). Custom filters can be passed as {class}`~brutus.data.Filter` objects.

The bolometric correction is

$$
{\rm BC}_X = 2.5 \log_{10} \left[ \frac{C_X\, L_0}{4\pi\, (10\,{\rm pc})^2\, \sigma T_{\rm eff}^4\, C_{X,{\rm zp}}} \right],
$$

with $L_0 = 3.0128 \times 10^{35}$ erg/s ($M_{\rm bol,\odot} = 4.74$). The default extinction law is Gordon et al. (2023) ({func}`~brutus.core.spectral.g23`, 912 Å – 32 µm, $R_V \in [2.3, 5.6]$); custom laws can be supplied with `law=` and `rv_range=`.

## References

- **SVO Filter Profile Service**, Rodrigo et al. 2012, 2020.
- **CALSPEC**, Bohlin et al. 2014, 2020.
- **BOSZ 2024**, Mészáros et al. 2024.
- **PHOENIX NewEra V3**, Hauschildt et al. 2025.
- **TLUSTY OSTAR2002 / BSTAR2006**, Lanz & Hubeny 2003, 2007.
- **ATLAS9**, Castelli & Kurucz 2003.
- **Extinction**, Gordon et al. 2023.
