# Model Grids

:::{warning}
**Provisional hosting and calibration status.** The MIST v1.2 (`vvcrit0.4` tracks), MIST v2.5, and PARSEC v2.0 grids are hosted provisionally on Zenodo (`10.5281/zenodo.25234171`, downloaded individually via `fetch_tracks` and `fetch_isos`); URLs and DOIs may later be aligned with Harvard Dataverse mirrors. Empirical corrections ({doc}`stellar_models`) and photometric offsets ({doc}`photometric_offsets`) are calibrated for MIST v1.2 with `nn_c3k.h5`, and for PARSEC v2.0 and MIST v2.5 with `open_stitch_r2000` (`fetch_calibrations`, `fetch_offsets`); for all other pairs, `brutus` warns and applies no corrections.
:::

## Defaults and opt-in downloads

Users do not need to download all model grids. Calling `fetch_tracks()`, `fetch_isos()`, `EEPTracks()`, or `Isochrone()` with no arguments uses **MIST v1.2 (`vvcrit0.0`)** for backwards compatibility, downloading only that single file. Passing a grid family name selects its non-rotating default (matching the legacy rotation rate $v/v_{\rm crit} = 0$ / $\omega_i = 0$), and explicit keys select any other rotation rate:

- `"MIST"` (or `"MIST_2.5"`) → `MIST_2.5_vvcrit0.0` (explicit: `MIST_2.5_vvcrit0.4`, `MIST_1.2_vvcrit0.0`, `MIST_1.2_vvcrit0.4`)
- `"PARSEC"` (or `"PARSEC_2.0"`) → `PARSEC_2.0_rot0.00` (explicit: `PARSEC_2.0_rot0.30` .. `PARSEC_2.0_rot0.99`)

```python
from brutus.core import EEPTracks, Isochrone

tracks = EEPTracks()              # default: MIST v1.2 (v/vcrit = 0.0)
mist25 = Isochrone("MIST")        # MIST v2.5 non-rotating default
parsec = Isochrone("PARSEC")      # PARSEC v2.0 non-rotating default
fast_rot = Isochrone("PARSEC_2.0_rot0.60")
print(parsec)  # Isochrone(model_set='PARSEC v2.0', file='PARSEC_2.0_iso_rot0.00.h5', ...)
```

## Track and isochrone grids

| Track set | Tracks (`fetch_tracks`) | Isochrones (`fetch_isos`) | [Fe/H] | [α/Fe] | Rotation |
|---|---|---|---|---|---|
| MIST v1.2 | `MIST_1.2_vvcrit0.0`, `MIST_1.2_vvcrit0.4` | `MIST_1.2_vvcrit0.0`, `MIST_1.2_vvcrit0.4` | −4 to +0.5 | 0 | $v/v_{\rm crit} \in \{0, 0.4\}$ |
| MIST v2.5 | `MIST_2.5_vvcrit0.0`, `MIST_2.5_vvcrit0.4` | `MIST_2.5_vvcrit0.0`, `MIST_2.5_vvcrit0.4` | −4 to +0.5 | −0.2 to +0.6 | $v/v_{\rm crit} \in \{0, 0.4\}$ |
| PARSEC v2.0 | `PARSEC_2.0_rot0.00` .. `PARSEC_2.0_rot0.99` | `PARSEC_2.0_rot0.00` .. `PARSEC_2.0_rot0.99` | −2.15 to +0.32 (MIST scale) | 0 | $\omega_i \in \{0.00, 0.30, 0.60, 0.80, 0.90, 0.95, 0.99\}$ ($0.10$–$600\,M_\odot$ at 0.00; $0.10$–$14\,M_\odot$ rotating) |

All files follow the MIST layouts read by {class}`~brutus.core.EEPTracks` and {class}`~brutus.core.Isochrone`, and carry a `model_set` attribute (`"MIST"`, `"MIST v2.5"`, `"PARSEC v2.0"`) that selects their empirical corrections. The PARSEC v2.0 tracks (Nguyen et al. 2022, 2025; with Costa et al. 2025 very massive stars for $\omega_i = 0$) have primary EEPs placed by the method of Dotter (2016) and monotonic pre-MS/MS secondary EEPs, and the PARSEC isochrones are built from them by the MIST isochrone construction (every 0.02 dex in $\log{\rm age}$, up to EEP 808). Surface [Fe/H] uses $\log_{10}(Z_{\rm surf}/0.0134)$ in isochrone files and $\log_{10}(Z/X)_{\rm surf} - \log_{10} 0.0181$ in track files, matching the original MIST v1.2 files.

For alpha-enhanced grids such as MIST v2.5, pass `afe=` to {func}`~brutus.analysis.populations.generate_isochrone_population_grid` and {func}`~brutus.analysis.populations.isochrone_population_loglike` during cluster fitting.
