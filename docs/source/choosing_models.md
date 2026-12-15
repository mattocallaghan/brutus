# Choosing Models

`brutus` separates stellar evolution models (which map initial mass, evolutionary phase, age, and composition to $T_{\rm eff}$, $\log g$, and $L$) from stellar atmosphere models (which map those surface parameters and extinction to bolometric corrections or spectra). Users download only the specific files they need because every `fetch_*` function fetches a single file on demand.

:::{note}
**Provisional hosting and defaults.** Original `brutus` defaults (MIST v1.2 `vvcrit0.0` paired with `nn_c3k.h5` on Harvard Dataverse) remain unchanged for backwards compatibility. Additional grids, emulators, SPHEREx filters, and empirical spectral and local track calibrations for `open_stitch_r2000` with PARSEC v2.0 and MIST v2.5 are hosted provisionally on Zenodo (`10.5281/zenodo.25234171`, toggled with `apply_cal=True`/`False` and `apply_corr=True`/`False`).
:::

## Quick recommendations

| Use case | Evolutionary grid (`EEPTracks` / `Isochrone`) | SED predictor (`FastNNPredictor` / `SpectralPredictor`) | Why |
|---|---|---|---|
| **Standard calibrated fits** (49 survey bands, Cardelli/Fitzpatrick extinction) | `MIST_1.2_vvcrit0.0` *(default)* | `FastNNPredictor()` (`nn_c3k`, *default*) | Calibrated empirical corrections and photometric offsets; smallest download |
| **Fast 88-band fits** (Gaia DR3, LSST, Euclid, Roman, HST, JWST; Gordon+2023 extinction) | `MIST_1.2_vvcrit0.0` or `MIST_2.5_vvcrit0.0` | `FastNNPredictor(nnfile="bosz2024")` or `"open_stitch"` | 0.58 MB per network; drop-in speed for `GridGenerator` and cluster fitting |
| **Alpha-enhanced populations** (thick disk, halo, globular clusters) | `MIST` / `MIST_2.5` (`vvcrit0.0`, `[alpha/Fe]` −0.2 to +0.6) | `bosz2024` (`−0.25` to `+0.50`) or `phoenix_newera` (`−0.2` to `+1.2`) | Both evolutionary and atmosphere grids vary `[alpha/Fe]` consistently |
| **Cool dwarfs (M/L dwarfs, $T_{\rm eff} < 2800$ K)** | `MIST_1.2_vvcrit0.0`, `MIST`, or `PARSEC` | `phoenix_newera` or `open_stitch` | Extends down to 0.10 $M_\odot$ and 2300 K (84 bands $\ge 2560$ Å for PHOENIX) |
| **Hot O/B stars ($T_{\rm eff} > 16000$ K)** | `MIST_1.2_vvcrit0.4`, `MIST_2.5_vvcrit0.4`, or `PARSEC_2.0_rot*` | `tlusty_ob` (NLTE) or `open_stitch` | Covers 15000 – 55000 K where BOSZ 2024 ends |
| **Custom filter curves, custom extinction laws, or spectra** | Any track or isochrone grid | `SpectralPredictor()` (`open_stitch_r2000`, *default*) | Single-file open-source R = 2000 composite (2300 – 55000 K, `[alpha/Fe]` −0.2 to +0.6) integrating any `Filter` and extinction law (requires `filters_v1.h5`) |
| **Stellar evolution systematics or rapid rotation** | `PARSEC` (default `rot0.00`, 0.10–600 $M_\odot$) or `PARSEC_2.0_rot0.30`..`0.99` (0.10–14 $M_\odot$) | Match the same SED predictor used for MIST | Isolates evolutionary-model and rotation differences across the full HRD at fixed atmosphere physics |

## `FastNNPredictor` vs `SpectralPredictor`

- **Use {class}`~brutus.core.neural_nets.FastNNPredictor`** when your bands are in `brutus.data.filters.ALL_FILTERS` (88 bands; 49 for `nn_c3k`) and you want the standard Gordon et al. (2023) extinction law (or Cardelli/Fitzpatrick for `nn_c3k`). Each network is ~0.58 MB and evaluates quickly in `GridGenerator` and cluster fitting.
- **Use {class}`~brutus.core.spectral.SpectralPredictor`** when you need custom transmission curves, non-standard extinction laws, synthetic spectra, or an ordered composite of grids (`modelfile=["phoenix_newera_r2000", "bosz2024_r2000", "tlusty_ob_r2000"]`). Each emulator is ~25 – 30 MB plus `filters_v1.h5` (0.87 MB).

## Checking which models are active

Every loader prints the active grid when `verbose=True` and reports it in `repr(...)`, `model_set`, and `sed_model`:

```python
from brutus.core import EEPTracks, Isochrone, FastNNPredictor
from brutus.core.spectral import SpectralPredictor

iso = Isochrone("MIST_2.5_vvcrit0.0", verbose=False)
nn = FastNNPredictor(filters=["PS_g", "PS_r", "LSST_i"], nnfile="bosz2024", verbose=False)
spec = SpectralPredictor(filters=["PS_g", "PS_r"], modelfile="open_stitch_r2000", verbose=False)

print(iso)   # Isochrone(model_set='MIST v2.5', file='MIST_2.5_iso_vvcrit0.0.h5', feh=[-4, 0.5], afe=[-0.2, 0.6])
print(nn)    # FastNNPredictor(sed_model='nn_bosz2024', nfilt=3)
print(spec)  # SpectralPredictor(sed_model='open_stitch_r2000', nfilt=2, law='g23')
```

See {doc}`model_grids` for full evolutionary-grid coverage and {doc}`spectral_seds` for full atmosphere-grid coverage and passband definitions.
