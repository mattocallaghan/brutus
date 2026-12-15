#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for pure-NumPy spectral and local track calibrations (brutus.core.calibration)."""

import h5py
import numpy as np
import pytest
from conftest import requires_data

from brutus.core import (
    EEPTracks,
    Isochrone,
    LocalTrackCorrection,
    SpectralCalibration,
)
from brutus.core.spectral import DEFAULT_SPECTRAL_MODEL, SpectralPredictor
from brutus.data.loader import FILTER_FILE


def _write_synthetic_spectral_cal(path):
    """Create a minimal synthetic cal_*.h5 file for self-contained unit tests."""
    knots_nm = np.array(
        [155.0, 300.0, 440.0, 550.0, 700.0, 992.0, 1650.0, 2200.0, 4600.0],
        dtype=np.float64,
    )
    k_lam = knots_nm.size + 2  # clamped cubic B-spline: len(u) + p - 1
    rng = np.random.default_rng(42)
    C_mean = np.zeros((5, k_lam), dtype=np.float64)
    C_mean[0] = np.linspace(-0.04, 0.04, k_lam)
    C_mean[1] = np.linspace(0.02, -0.02, k_lam)
    log_d0 = np.full(k_lam, np.log(0.015), dtype=np.float64)
    d_mod = np.zeros((4, k_lam), dtype=np.float64)
    L0 = rng.normal(0.0, 0.02, size=(k_lam, 3))
    L_mod = np.zeros((4, k_lam, 3), dtype=np.float64)
    filter_names = np.array(["PS_g", "PS_r", "2MASS_Ks"], dtype="S")
    dm_band = np.array([-0.012, 0.008, 0.0], dtype=np.float64)
    sig_band = np.array([0.005, 0.004, 0.006], dtype=np.float64)

    with h5py.File(path, "w") as f:
        f.attrs["sed_model"] = "open_stitch_r2000"
        f.attrs["model_set"] = "mist25"
        f.attrs["bolometric_zero_mean"] = True
        f.attrs["degree"] = 3
        f.create_dataset("knots_nm", data=knots_nm)
        f.create_dataset("C_mean", data=C_mean)
        f.create_dataset("log_d0", data=log_d0)
        f.create_dataset("d_mod", data=d_mod)
        f.create_dataset("L0", data=L0)
        f.create_dataset("L_mod", data=L_mod)
        f.create_dataset("filter_names", data=filter_names)
        f.create_dataset("dm_band", data=dm_band)
        f.create_dataset("sig_band", data=sig_band)
    return path


def _write_synthetic_track_cal(path):
    """Create a minimal safeguarded LocalTrackCorrection .h5 file."""
    from brutus.core.calibration import _eval_clamped_bspline

    def make_t(a, p):
        return np.concatenate([np.full(p + 1, a[0]), a[1:-1], np.full(p + 1, a[-1])])

    tm = make_t(np.array([-1.0, -0.5, 0.0, 0.35]), 2)
    te = make_t(np.array([202.0, 353.0, 454.0, 707.0]), 2)
    tf = make_t(np.array([-2.3, -1.2, 0.0, 0.4]), 1)
    km, ke, kf = tm.size - 3, te.size - 3, tf.size - 2

    rng = np.random.default_rng(7)
    coef = rng.normal(0.0, 0.02, size=(2, km, ke, kf))
    # Enforce exact solar orthogonality
    bm_s = _eval_clamped_bspline(np.array([0.0]), tm, 2)[0]
    be_s = _eval_clamped_bspline(np.array([353.0]), te, 2)[0]
    bf_s = _eval_clamped_bspline(np.array([0.0]), tf, 1)[0]
    b_sun = np.einsum("i,j,k->ijk", bm_s, be_s, bf_s)
    proj = np.sum(coef * b_sun[None], axis=(1, 2, 3), keepdims=True) / np.sum(b_sun**2)
    coef = coef - proj * b_sun[None]

    with h5py.File(path, "w") as f:
        f.attrs["model_set"] = "mist25"
        f.attrs["sed_model"] = "open_stitch_r2000"
        f.attrs["deg_m"] = 2
        f.attrs["deg_e"] = 2
        f.attrs["deg_f"] = 1
        f.attrs["max_dex"] = 0.05
        f.attrs["feh_lo_decay"] = -2.5
        f.attrs["include_teff_in_logl"] = True
        f.create_dataset("tm", data=tm)
        f.create_dataset("te", data=te)
        f.create_dataset("tf", data=tf)
        f.create_dataset("coef_anchored", data=coef)
    return path


def _write_tiny_iso(path):
    labels = ["mini", "mass", "logl", "logt", "logr", "logg", "feh_surf", "afe_surf"]
    pred = np.zeros((2, 1, 2, 6, len(labels)))
    pred[..., 0] = pred[..., 1] = np.linspace(0.3, 1.0, 6)
    pred[..., 2] = np.linspace(-1.5, 0.0, 6)
    pred[..., 3] = np.linspace(3.55, 3.76, 6)
    pred[..., 4] = np.linspace(-0.4, 0.0, 6)
    pred[..., 5] = np.linspace(4.9, 4.44, 6)
    with h5py.File(path, "w") as f:
        f["feh"], f["afe"], f["loga"] = [-1.0, 0.0], [0.0], [9.0, 9.5]
        f["eep"] = np.array([220.0, 260.0, 300.0, 353.0, 400.0, 454.0])
        f["predictions"] = pred
        f["predictions"].attrs["labels"] = np.array(labels, dtype="S")
        f.attrs["model_set"] = "MIST v2.5"
    return path


def _write_tiny_tracks(path):
    cols = ["initial_mass", "EEP", "initial_[Fe/H]", "initial_[a/Fe]", "star_mass"]
    cols += ["[Fe/H]", "[a/Fe]", "log_age", "log_Teff", "log_g", "log_L", "log_R"]
    with h5py.File(path, "w") as f:
        for feh in (-1.0, 0.0):
            rows = [
                (m, e, feh, 0.0, m, feh, 0.0, 8.0 + 0.005 * e, 3.65, 4.6, -0.5, -0.2)
                for m in (0.4, 0.8, 1.0)
                for e in (220.0, 300.0, 353.0, 454.0)
            ]
            f[f"{feh:.2f}/0.00/0.00"] = np.array(rows, dtype=[(c, "f8") for c in cols])
        f["index"] = np.array([b"-1.00/0.00/0.00", b"0.00/0.00/0.00"])
        f.attrs["model_set"] = "MIST v2.5"
    return path


class TestLocalTrackCorrection:
    def test_solar_anchor_and_outer_decay_and_nan_safety(self, tmp_path):
        tc = LocalTrackCorrection(_write_synthetic_track_cal(tmp_path / "c.h5"))
        # Exact zero at Solar anchor
        dt_sun, dr_sun = tc(1.0, 353.0, 0.0)
        assert abs(dt_sun) < 1e-14 and abs(dr_sun) < 1e-14
        # Smooth decay to ~0 at massive uncalibrated star and ultra-metal-poor halo
        dt_hi, dr_hi = tc(5.0, 350.0, 0.0)
        dt_halo, dr_halo = tc(0.8, 580.0, -3.5)
        assert abs(dt_hi) < 1e-3 and abs(dr_hi) < 1e-3
        assert abs(dt_halo) < 1e-3 and abs(dr_halo) < 1e-3
        # Non-zero inside calibrated M-dwarf box and bounded by max_dex
        dt_m, dr_m = tc(
            np.array([0.35, np.nan]), np.array([250.0, np.nan]), np.array([0.0, 0.0])
        )
        assert abs(dt_m[0]) > 1e-5 and abs(dt_m[0]) <= tc.max_dex
        assert dt_m[1] == 0.0 and dr_m[1] == 0.0

    def test_isochrone_and_eeptracks_apply_stefan_boltzmann(self, tmp_path):
        cal_path = _write_synthetic_track_cal(tmp_path / "c.h5")
        tc = LocalTrackCorrection(cal_path)

        # Isochrone: object and path give identical results & obey L ~ R^2 T^4
        iso = Isochrone(mistfile=_write_tiny_iso(tmp_path / "iso.h5"), verbose=False)
        raw = iso.get_predictions(feh=0.0, loga=9.2, apply_corr=False)
        cal_obj = iso.get_predictions(feh=0.0, loga=9.2, corr_params=tc)
        cal_str = iso.get_predictions(feh=0.0, loga=9.2, corr_params=str(cal_path))
        np.testing.assert_allclose(cal_obj, cal_str, atol=1e-15)

        dt, dr = tc(raw[:, 0], iso.eep_u, np.zeros_like(iso.eep_u))
        np.testing.assert_allclose(cal_obj[:, 3] - raw[:, 3], dt, atol=1e-14)
        np.testing.assert_allclose(
            cal_obj[:, 2] - raw[:, 2], 4.0 * dt + 2.0 * dr, atol=1e-14
        )
        np.testing.assert_allclose(cal_obj[:, 4] - raw[:, 4], dr, atol=1e-14)
        np.testing.assert_allclose(cal_obj[:, 5] - raw[:, 5], -2.0 * dr, atol=1e-14)

        # EEPTracks: 1D & 2D labels + logr optional column
        tracks = EEPTracks(
            mistfile=_write_tiny_tracks(tmp_path / "trk.h5"),
            predictions=[
                "loga",
                "logl",
                "logt",
                "logg",
                "logr",
                "feh_surf",
                "afe_surf",
            ],
            verbose=False,
            use_cache=False,
        )
        lbl = np.array([[0.4, 260.0, 0.0, 0.0], [1.0, 353.0, 0.0, 0.0]])
        t_raw = tracks.get_predictions(lbl, apply_corr=False)
        t_cal = tracks.get_predictions(lbl, corr_params=cal_path)
        dt2, dr2 = tc(lbl[:, 0], lbl[:, 1], lbl[:, 2])
        np.testing.assert_allclose(t_cal[:, 2] - t_raw[:, 2], dt2, atol=1e-14)
        np.testing.assert_allclose(
            t_cal[:, 1] - t_raw[:, 1], 4.0 * dt2 + 2.0 * dr2, atol=1e-14
        )
        np.testing.assert_allclose(t_cal[:, 3] - t_raw[:, 3], -2.0 * dr2, atol=1e-14)
        np.testing.assert_allclose(t_cal[:, 4] - t_raw[:, 4], dr2, atol=1e-14)
        # Solar row strictly unchanged
        np.testing.assert_allclose(t_cal[1], t_raw[1], atol=1e-14)


class TestSpectralCalibration:
    def test_bolometric_conservation_and_cov_psd(self, tmp_path):
        cal = SpectralCalibration(_write_synthetic_spectral_cal(tmp_path / "cal.h5"))
        wave = np.geomspace(1500.0, 50000.0, 2000)
        flux = (wave / 5500.0) ** -2.0 * np.exp(-3000.0 / wave)
        flux_2d = np.vstack([flux, 2.0 * flux])
        lt = np.log10([5772.0, 3500.0])
        lg = np.array([4.44, 4.8])
        fe = np.array([0.0, -0.5])

        f_cal = cal.apply_flux(wave, flux_2d, lt, lg, fe)
        edges = np.concatenate([[wave[0]], 0.5 * (wave[1:] + wave[:-1]), [wave[-1]]])
        dlam = np.diff(edges)
        np.testing.assert_allclose(
            np.sum(f_cal * dlam, axis=1), np.sum(flux_2d * dlam, axis=1), rtol=1e-12
        )
        assert not np.allclose(f_cal, flux_2d)

        # Unseen filter gets 0 offset
        dm = cal.band_offsets(["PS_g", "DECam_r", "2MASS_Ks"])
        np.testing.assert_allclose(dm, [-0.012, 0.0, 0.0])

    def test_spectral_predictor_opt_in_calfile_and_sed_cov(self, tmp_path):
        requires_data(FILTER_FILE)
        model_path = requires_data(DEFAULT_SPECTRAL_MODEL)
        cal_path = _write_synthetic_spectral_cal(tmp_path / "cal.h5")

        filters = ["PS_g", "PS_r", "DECam_z", "2MASS_Ks"]
        p_raw = SpectralPredictor(
            filters=filters, modelfile=model_path, apply_cal=False, verbose=False
        )
        p_cal = SpectralPredictor(
            filters=filters, modelfile=model_path, calfile=cal_path, verbose=False
        )
        p_zp = SpectralPredictor(
            filters=filters,
            modelfile=model_path,
            calfile=cal_path,
            apply_zp=True,
            verbose=False,
        )
        sun = dict(logt=np.log10(5772.0), logg=4.44, feh_surf=0.0, logl=0.0, afe=0.0)
        m_raw = p_raw.sed(**sun, av=0.2, rv=3.1, dist=10.0)
        m_cal = p_cal.sed(**sun, av=0.2, rv=3.1, dist=10.0)
        m_zp = p_zp.sed(**sun, av=0.2, rv=3.1, dist=10.0)

        assert not np.allclose(m_cal, m_raw)
        # apply_zp adds exact dm_band to magnitudes (0 for unseen DECam_z & pinned 2MASS_Ks)
        np.testing.assert_allclose(m_zp - m_cal, [-0.012, 0.008, 0.0, 0.0], atol=1e-12)

        # Pregrid matches direct integration with calibration active
        p_cal_direct = SpectralPredictor(
            filters=filters,
            modelfile=model_path,
            calfile=cal_path,
            use_pregrid=False,
            verbose=False,
        )
        avs = np.linspace(0.0, 2.0, 20)
        x = np.vstack(
            [
                np.full(20, 4500.0),
                np.full(20, 4.6),
                np.zeros(20),
                np.zeros(20),
                avs,
                np.full(20, 3.1),
            ]
        )
        np.testing.assert_allclose(p_cal.nneval(x), p_cal_direct.nneval(x), atol=1e-3)

        # Correlated covariance projection works on unseen DECam_z too and is symmetric PSD
        cov_mag = p_cal.sed_cov(
            logt=sun["logt"],
            logg=sun["logg"],
            feh_surf=sun["feh_surf"],
            av=0.2,
            rv=3.1,
            include_band_floor=True,
            units="mag",
        )
        assert cov_mag.shape == (4, 4)
        np.testing.assert_allclose(cov_mag, cov_mag.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(cov_mag) >= 0.0)
        assert np.all(np.diag(cov_mag) > 0.0)

    def test_spherex_102_channels_work_with_calibrated_predictor(self, tmp_path):
        from brutus.data.loader import SPHEREX_FILTER_FILE, load_spherex_filters

        requires_data(SPHEREX_FILTER_FILE)
        model_path = requires_data(DEFAULT_SPECTRAL_MODEL)
        cal_path = _write_synthetic_spectral_cal(tmp_path / "cal.h5")

        spx = load_spherex_filters()
        assert len(spx) == 102
        pred = SpectralPredictor(
            filters=spx, modelfile=model_path, calfile=cal_path, verbose=False
        )
        m = pred.sed(
            logt=np.log10(5772.0),
            logg=4.44,
            feh_surf=0.0,
            logl=0.0,
            av=0.1,
            rv=3.1,
            dist=10.0,
        )
        assert m.shape == (102,) and np.all(np.isfinite(m))
        cov = pred.sed_cov(
            logt=np.log10(5772.0), logg=4.44, feh_surf=0.0, av=0.1, rv=3.1, units="mag"
        )
        assert cov.shape == (102, 102)
        np.testing.assert_allclose(cov, cov.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(cov) >= -1e-12)

    def test_default_calibration_loads_parsec_and_can_be_toggled_or_switched(self):
        requires_data(FILTER_FILE)
        requires_data(DEFAULT_SPECTRAL_MODEL)
        requires_data("cal_parsec_v2.0_open_stitch_r2000.h5")
        requires_data("cal_mist_v2.5_open_stitch_r2000.h5")

        filters = ["PS_g", "PS_r", "2MASS_Ks"]
        p_default = SpectralPredictor(filters=filters, verbose=False)
        p_raw = SpectralPredictor(filters=filters, apply_cal=False, verbose=False)
        p_mist = SpectralPredictor(
            filters=filters, calfile="mist_v2.5_open_stitch_r2000", verbose=False
        )

        assert p_default.calibration is not None
        assert p_default.calibration.path.name == "cal_parsec_v2.0_open_stitch_r2000.h5"
        assert p_raw.calibration is None
        assert p_mist.calibration is not None
        assert p_mist.calibration.path.name == "cal_mist_v2.5_open_stitch_r2000.h5"

        sun = dict(logt=np.log10(5772.0), logg=4.44, feh_surf=0.0, logl=0.0, afe=0.0)
        assert not np.allclose(
            p_default.sed(**sun, av=0.1, rv=3.1, dist=10.0),
            p_raw.sed(**sun, av=0.1, rv=3.1, dist=10.0),
        )

    def test_pair_lookup_prefers_local_track_h5_over_tier1_txt(
        self, tmp_path, monkeypatch
    ):
        from brutus.core.individual import _calibrated_corr_params

        iso = Isochrone(mistfile=_write_tiny_iso(tmp_path / "iso.h5"), verbose=False)
        _write_synthetic_track_cal(tmp_path / "corrections_mist_v2.5_fake_sed.h5")
        (tmp_path / "corrections_mist_v2.5_fake_sed.txt").write_text(
            "dtdm 0.05\ndrdm -0.05\nmsto_smooth 25.0\nfeh_scale 0.3\n"
        )
        monkeypatch.setattr(
            "brutus.core.individual._find_data_file",
            lambda names, fetcher=None: (
                tmp_path / names[0]
                if (tmp_path / names[0]).is_file()
                else (_ for _ in ()).throw(FileNotFoundError(names[0]))
            ),
        )
        corr = _calibrated_corr_params(iso, "fake_sed")
        assert isinstance(corr, LocalTrackCorrection)

    @pytest.mark.slow
    def test_grid_generator_and_bruteforce_fit_with_calibrated_spectral_predictor(
        self, tmp_path
    ):
        from scipy.stats import chi2

        from brutus.analysis import BruteForce
        from brutus.core import GridGenerator, StarEvolTrack, StarGrid
        from brutus.data import load_models
        from brutus.utils import inv_magnitude

        requires_data(FILTER_FILE)
        requires_data(DEFAULT_SPECTRAL_MODEL)
        requires_data("PARSEC_2.0_EEPtrk_rot0.00.h5")
        requires_data("cal_parsec_v2.0_open_stitch_r2000.h5")
        requires_data("corrections_parsec_v2.0_open_stitch_r2000.h5")

        bands = [
            "Gaia_G_DR3",
            "Gaia_BP_DR3",
            "Gaia_RP_DR3",
            "LSST_g",
            "LSST_r",
            "2MASS_Ks",
            "Roman_F146",
        ]
        tracks = EEPTracks("PARSEC", verbose=False)
        spec = SpectralPredictor(filters=bands, verbose=False)
        gen = GridGenerator(tracks, predictor=spec, verbose=False)
        gfile = tmp_path / "parsec_spectral_grid.h5"
        gen.make_grid(
            mini_grid=np.array([0.8, 0.9, 1.0, 1.1, 1.2]),
            eep_grid=np.array([300.0, 350.0, 400.0, 450.0]),
            feh_grid=np.array([-0.5, 0.0, 0.25]),
            afe_grid=np.array([0.0]),
            smf_grid=np.array([0.0]),
            output_file=gfile,
            verbose=False,
        )

        models, labels, lmask = load_models(gfile, filters=bands, verbose=False)
        grid = StarGrid(models, labels, lmask, filters=bands)
        bf = BruteForce(grid, verbose=False)

        star = StarEvolTrack(tracks, predictor=spec, verbose=False)
        sed, _, _ = star.get_seds(
            mini=1.0, eep=350.0, feh=0.0, av=0.35, rv=3.3, dist=800.0
        )
        rng = np.random.default_rng(123)
        merr = np.full(len(bands), 0.02)
        flux, ferr = inv_magnitude(sed + rng.normal(0.0, merr), merr)
        out = tmp_path / "fit_out.h5"
        bf.fit(
            flux[None],
            ferr[None],
            np.ones((1, len(bands)), dtype=bool),
            data_labels=np.array([0]),
            save_file=str(out),
            parallax=np.array([1000.0 / 800.0]),
            parallax_err=np.array([0.05]),
            data_coords=np.array([[180.0, 45.0]]),
            Ndraws=100,
            rstate=rng,
            verbose=False,
        )

        with h5py.File(out, "r") as f:
            d_med = float(np.median(f["samps_dist"][0]))
            av_med = float(np.median(f["samps_red"][0]))
            pval = float(
                chi2.sf(f["obj_chi2min"][0], max(int(f["obj_Nbands"][0]) - 3, 1))
            )
        assert abs(d_med - 0.8) < 0.1
        assert abs(av_med - 0.35) < 0.15
        assert pval > 1e-3
