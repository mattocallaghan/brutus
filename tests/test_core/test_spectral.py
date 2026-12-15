#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Tests for the spectral SED predictor (brutus.core.spectral).

Passband, zero-point and extinction tests need no data files. Tests of the
emulator itself are skipped unless ``open_stitch_r2000.h5`` is in
``data/DATAFILES`` or the data cache.
"""

import numpy as np
import pytest
from conftest import requires_data

from brutus.core.spectral import (
    AB_FNU,
    C_ANGSTROM,
    DEFAULT_SPECTRAL_MODEL,
    SIGMA_SB,
    SPECTRAL_MODELS,
    SpectralPredictor,
    g23,
    passband_weights,
    planck_mag,
    zero_point_counts,
)
from brutus.data.loader import FILTER_FILE, Filter

WAVE = np.geomspace(3000.0, 30000.0, 4000)


def magnitudes(flux, W, zp):
    return -2.5 * np.log10((flux @ W) / zp)


def tophat(lo, hi, detector="photon", mag_sys="AB"):
    w = np.linspace(lo - 10, hi + 10, 500)
    t = ((w >= lo) & (w <= hi)).astype(float)
    return Filter(f"top{lo}", mag_sys, detector, w, t)


class TestPassbands:
    def test_flat_fnu_source_has_zero_ab_magnitude(self):
        filters = [tophat(4000, 5000, "photon"), tophat(8000, 12000, "energy")]
        W, zp = passband_weights(WAVE, filters), zero_point_counts(WAVE, filters)
        flat_fnu = AB_FNU * C_ANGSTROM / WAVE**2
        np.testing.assert_allclose(magnitudes(flat_fnu, W, zp), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            magnitudes(3.0 * flat_fnu, W, zp), -2.5 * np.log10(3.0)
        )

    def test_photon_counting_weights_are_energy_weights_times_wavelength(self):
        Wp = passband_weights(WAVE, [tophat(4000, 5000, "photon")])
        We = passband_weights(WAVE, [tophat(4000, 5000, "energy")])
        np.testing.assert_allclose(Wp[:, 0], We[:, 0] * WAVE)

    def test_unit_transmission_weights_sum_to_the_grid_span(self):
        # flat transmission of 1 everywhere: weights sum to the grid's span
        f = Filter("one", "AB", "energy", WAVE, np.ones_like(WAVE))
        assert passband_weights(WAVE, [f]).sum() == pytest.approx(WAVE[-1] - WAVE[0])

    def test_filter_extending_beyond_the_grid_raises(self):
        with pytest.raises(ValueError, match="extends beyond"):
            passband_weights(WAVE, [tophat(25000, 40000)])

    def test_counts_match_sedpy(self):
        # sedpy 0.4.1 Filter("g", data=(w, t)).obj_counts(WAVE, spec)
        w = np.linspace(3990.0, 5010.0, 500)
        t = np.exp(-0.5 * ((w - 4500.0) / 200.0) ** 2)
        ours = Filter("g", "AB", "photon", w, t)
        spec = (WAVE / 5000.0) ** -3.0 * 1e-15
        counts = spec @ passband_weights(WAVE, [ours])[:, 0]
        assert counts == pytest.approx(3.0778657552957796e-09, rel=1e-12)

    def test_planck_mag_integrates_to_stefan_boltzmann_flux(self):
        w = np.geomspace(100.0, 2.0e6, 20000)
        teff = np.array([3500.0, 5772.0, 25000.0])
        flux = 10.0 ** (-0.4 * planck_mag(w, teff))
        bol = np.trapezoid(flux, w, axis=1)
        np.testing.assert_allclose(bol, SIGMA_SB * teff**4, rtol=1e-4)

    def test_vega_has_zero_magnitude_in_vega_bands(self):
        from brutus.data import load_vega

        requires_data(FILTER_FILE)
        vw, vf = load_vega()
        filters = [
            tophat(5000, 6000, "photon", "Vega"),
            tophat(20000, 23000, "energy", "Vega"),
        ]
        W, zp = passband_weights(vw, filters), zero_point_counts(vw, filters)
        np.testing.assert_allclose(magnitudes(vf, W, zp), 0.0, atol=1e-12)


class TestG23:
    # dust_extinction 1.7 G23(Rv) at these wavelengths [Angstrom]
    WAVE = np.array([1000.0, 1500.0, 2175.0, 3150.0, 5500.0, 1e4, 2.2e4, 9.7e4, 2.5e5])
    # fmt: off
    REF = {
        2.5: [7.0716296727, 3.6198066926, 3.9207311431, 2.0227645001, 0.9982049541,
              0.3207570480, 0.0686489185, 0.0769625952, 0.0325947596],
        3.1: [5.1440831083, 2.8235470407, 3.2203580852, 1.7840044969, 0.9985059684,
              0.3956803260, 0.1031100292, 0.0841023183, 0.0352095443],
        5.0: [2.0921343813, 1.5628025920, 2.1114340768, 1.4059678251, 0.9989825743,
              0.5143088496, 0.1576734545, 0.0954068799, 0.0393496201],
    }
    # fmt: on

    @pytest.mark.parametrize("rv", [2.5, 3.1, 5.0])
    def test_g23_matches_tabulated_reference_values(self, rv):
        np.testing.assert_allclose(g23(self.WAVE, rv), self.REF[rv], rtol=0, atol=1e-9)

    def test_g23_outside_its_rv_and_wavelength_range_raises(self):
        with pytest.raises(ValueError, match="R\\(V\\)"):
            g23(self.WAVE, 6.0)
        with pytest.raises(ValueError, match="912"):
            g23(np.array([500.0]), 3.1)


FILTERS = ["PS_g", "PS_r", "2MASS_Ks"]
SUN = dict(logt=np.log10(5772.0), logg=4.44, feh_surf=0.0, logl=0.0, afe=0.0)


@pytest.fixture(scope="module")
def predictor():
    requires_data(FILTER_FILE)
    path = requires_data(DEFAULT_SPECTRAL_MODEL)
    return SpectralPredictor(filters=FILTERS, modelfile=path, verbose=False)


class TestSpectralPredictor:
    def test_sed_model_is_named_after_the_emulator_file(self, predictor):
        assert predictor.sed_model == "open_stitch_r2000"

    def test_solar_surface_flux_integrates_to_sigma_t4(self, predictor):
        e = predictor.emulator
        f = e.flux(np.log10(5772.0), 4.44, 0.0)[0]
        assert np.trapezoid(f, e.wave) / (SIGMA_SB * 5772.0**4) == pytest.approx(
            1.0, abs=0.005
        )

    def test_sun_at_10pc_matches_willmer_2018(self, predictor):
        m = predictor.sed(**SUN, av=0.0, rv=3.1, dist=10.0)
        np.testing.assert_allclose(m, [5.03, 4.64, 3.27], atol=0.05)

    @pytest.mark.parametrize(
        "change",
        [
            dict(afe=0.8),
            dict(logt=np.log10(65000.0)),
            dict(logt=np.log10(40000.0), logg=1.0),
        ],
        ids=["alpha outside range", "too hot", "hot low gravity"],
    )
    def test_star_outside_the_training_domain_is_nan(self, predictor, change):
        assert np.all(
            np.isnan(predictor.sed(**{**SUN, **change}, av=0.0, rv=3.1, dist=10.0))
        )

    def test_rv_outside_the_extinction_law_is_nan(self, predictor):
        assert np.all(np.isnan(predictor.sed(**SUN, av=0.5, rv=6.0, dist=10.0)))

    def test_nneval_columns_are_evaluated_independently(self, predictor):
        x = np.array(
            [
                [5772.0, 4.44, 0.0, 0.0, av, rv]
                for av, rv in [(0, 3.1), (1, 3.1), (1, 4.0)]
            ]
        ).T
        together = predictor.nneval(x)
        assert together.shape == (3, 3)
        for j in range(3):
            np.testing.assert_allclose(
                predictor.nneval(x[:, j]), together[:, j], rtol=1e-12
            )

    def test_extinction_dims_blue_bands_more_than_red(self, predictor):
        m0 = predictor.sed(**SUN, av=0.0, rv=3.1, dist=10.0)
        m1 = predictor.sed(**SUN, av=1.0, rv=3.1, dist=10.0)
        assert np.all(m1 > m0) and (m1 - m0)[0] > (m1 - m0)[2]  # g dims more than Ks

    def test_pregrid_matches_direct_extinction_integration(self, predictor):
        direct = SpectralPredictor(
            filters=FILTERS,
            modelfile=requires_data(DEFAULT_SPECTRAL_MODEL),
            verbose=False,
            use_pregrid=False,
        )
        for av, rv in [(0.0, 3.1), (1.2, 3.1), (2.5, 4.2), (5.0, 2.6)]:
            m_fast = predictor.sed(**SUN, av=av, rv=rv, dist=10.0)
            m_exact = direct.sed(**SUN, av=av, rv=rv, dist=10.0)
            np.testing.assert_allclose(m_fast, m_exact, atol=1e-3)

    def test_grid_reddening_fit_reproduces_the_exact_photometry(
        self, predictor, eep_tracks
    ):
        from brutus.core.grid_generation import GridGenerator

        gen = GridGenerator(eep_tracks, verbose=False, predictor=predictor)
        gen.make_grid(
            mini_grid=np.array([1.0]),
            eep_grid=np.array([350.0]),
            feh_grid=np.array([0.0]),
            afe_grid=np.array([0.0]),
            smf_grid=np.array([0.0]),
            verbose=False,
        )
        m0, a, b = np.array([gen.grid_seds[0][f] for f in FILTERS]).T
        assert np.all(np.isfinite([m0, a, b]))
        # brutus's fit m = m0 + A_V (a + b R_V) reproduces the exact photometry
        params = gen.grid_params[0]
        star = dict(
            logt=params["logt"],
            logg=params["logg"],
            feh_surf=params["feh_surf"],
            logl=params["logl"],
            afe=params["afe_surf"],
        )
        exact = predictor.sed(**star, av=0.6, rv=3.3, dist=1000.0)
        np.testing.assert_allclose(m0 + 0.6 * (a + 3.3 * b), exact, atol=0.01)


class TestEmulatorSets:
    """All registered spectral emulators, lightweight FastNN models, and emulator lists."""

    @pytest.fixture(scope="class")
    def files(self):
        return {k: requires_data(f) for k, f in SPECTRAL_MODELS.items()}

    def test_alpha_enhanced_grids_vary_alpha_and_solar_only_grids_reject_it(
        self, files
    ):
        p = SpectralPredictor(
            ["PS_g", "2MASS_Ks"], modelfile=files["phoenix_newera_r2000"], verbose=False
        )
        b = SpectralPredictor(
            ["PS_g", "2MASS_Ks"], modelfile=files["bosz2024_r2000"], verbose=False
        )
        ck = SpectralPredictor(
            ["PS_g", "2MASS_Ks"], modelfile=files["atlas9_ck03_r2000"], verbose=False
        )
        star = [4500.0, 4.5, 0.0, 0.4, 0.0, 3.1]
        solar = [4500.0, 4.5, 0.0, 0.0, 0.0, 3.1]
        assert np.isfinite(p.nneval(star)).all()
        assert np.isfinite(b.nneval(star)).all()
        assert np.isnan(ck.nneval(star)).all()  # CK03 has [alpha/Fe] = 0 only
        assert not np.allclose(p.nneval(star), p.nneval(solar))
        assert not np.allclose(b.nneval(star), b.nneval(solar))

    def test_tlusty_covers_o_and_b_stars_that_bosz_does_not(self, files):
        o = SpectralPredictor(
            ["PS_g", "PS_r"], modelfile=files["tlusty_ob_r2000"], verbose=False
        )
        b = SpectralPredictor(
            ["PS_g", "PS_r"], modelfile=files["bosz2024_r2000"], verbose=False
        )
        star = [30000.0, 4.0, 0.0, 0.0, 0.0, 3.1]
        assert np.isfinite(o.nneval(star)).all() and np.isnan(b.nneval(star)).all()
        g_r = np.diff(o.nneval(star))[0]  # BC_r - BC_g = g - r
        assert -0.6 < g_r < -0.3  # a 30,000 K star is blue: g - r near -0.45 (AB)

    def test_a_list_takes_each_star_from_the_first_emulator_that_covers_it(self, files):
        names = ["phoenix_newera_r2000", "bosz2024_r2000", "tlusty_ob_r2000"]
        both = SpectralPredictor(["PS_g", "PS_r"], modelfile=names, verbose=False)
        assert both.sed_model == "phoenix_newera_r2000+bosz2024_r2000+tlusty_ob_r2000"
        x = np.array(
            [
                [3000, 4.5, 0, 0, 0.5, 3.1],
                [14000, 4.0, 0, 0, 0.5, 3.1],
                [40000, 4.0, 0, 0, 0.5, 3.1],
            ]
        ).T
        bc = both.nneval(x)
        for col, name in zip(range(3), names):
            single = SpectralPredictor(
                ["PS_g", "PS_r"], modelfile=files[name], verbose=False
            )
            np.testing.assert_allclose(bc[:, col], single.nneval(x[:, col]))
        assert np.isnan(
            both.nneval([80000.0, 4.0, 0.0, 0.0, 0.0, 3.1])
        ).all()  # no emulator covers it

    @pytest.mark.parametrize(
        "grid,teff,logg",
        [
            ("bosz2024", 5772.0, 4.44),
            ("marcs_bosz", 5772.0, 4.44),
            ("atlas9_bosz", 10000.0, 4.0),
            ("atlas9_ck03", 5772.0, 4.44),
            ("phoenix_newera", 5772.0, 4.44),
            ("tlusty_ob", 25000.0, 4.0),
            ("open_stitch", 5772.0, 4.44),
            ("c3k_v1.3", 5772.0, 4.44),
        ],
    )
    def test_lightweight_fastnn_matches_its_spectral_emulator(
        self, files, grid, teff, logg
    ):
        from brutus.core.neural_nets import FastNNPredictor

        requires_data(f"nn_{grid}.h5")
        nn = FastNNPredictor(filters=FILTERS, nnfile=grid, verbose=False)
        spec = SpectralPredictor(
            filters=FILTERS,
            modelfile=files[f"{grid}_r2000"],
            apply_cal=False,
            verbose=False,
        )
        star = dict(logt=np.log10(teff), logg=logg, feh_surf=0.0, logl=0.0, afe=0.0)
        m_nn = nn.sed(**star, av=0.5, rv=3.1, dist=10.0)
        m_spec = spec.sed(**star, av=0.5, rv=3.1, dist=10.0)
        assert np.all(np.isfinite(m_nn)) and np.all(np.isfinite(m_spec))
        np.testing.assert_allclose(m_nn, m_spec, atol=0.05)

    def test_fastnn_rejects_spectral_emulator_name_and_repr_names_the_grid(self, files):
        from brutus.core.neural_nets import FastNNPredictor

        with pytest.raises(ValueError, match="SpectralPredictor"):
            FastNNPredictor(filters=FILTERS, nnfile="bosz2024_r2000", verbose=False)
        requires_data("nn_bosz2024.h5")
        nn = FastNNPredictor(filters=FILTERS, nnfile="bosz2024", verbose=False)
        spec = SpectralPredictor(
            filters=FILTERS, modelfile="bosz2024_r2000", verbose=False
        )
        assert "nn_bosz2024" in repr(nn)
        assert "bosz2024_r2000" in repr(spec)
