#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Tests for the stored filter curves (`brutus.data.load_filters`) and the code
that builds their file (`brutus.data._build_filters`).

The builder is tested against a fake SVO service. Tests of the stored file
skip without ``filters_v1.h5``. Set ``BRUTUS_CHECK_SOURCES=1`` to also
download every curve from SVO and the Vega spectrum from CALSPEC and check
that the stored copies match them exactly.
"""

import os
import re

import h5py
import numpy as np
import pytest
from conftest import requires_data

from brutus.data import (
    _build_filters,
    fetch_nns,
    filters,
    load_filters,
    load_vega,
    loader,
)
from brutus.data.filters import ALL_FILTERS, FILTERS

VOTABLE = b"""<?xml version="1.0"?>
<VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.1"><RESOURCE><TABLE>
<PARAM name="DetectorType" value="0"/>
<PARAM name="MagSys" value="Vega"/>
<FIELD name="Wavelength"/><FIELD name="Transmission"/>
<DATA><TABLEDATA>
<TR><TD>20000</TD><TD>0.0</TD></TR>
<TR><TD>21000</TD><TD>0.9</TD></TR>
<TR><TD>22000</TD><TD>0.0</TD></TR>
</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"""

CHECK_SOURCES = os.environ.get("BRUTUS_CHECK_SOURCES") == "1"


class _Response:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def fake_svo(monkeypatch):
    """Serve VOTABLE for every SVO request and a two-point Vega spectrum."""
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return _Response(VOTABLE)

    monkeypatch.setattr(_build_filters, "urlopen", urlopen)
    monkeypatch.setattr(
        _build_filters, "download_vega", lambda: (np.array([1e3, 1e6]), np.ones(2))
    )
    return calls


@pytest.fixture
def stored(monkeypatch, tmp_path):
    """Read the filter file from tmp_path."""
    path = tmp_path / loader.FILTER_FILE
    monkeypatch.setattr(loader, "_find_data_file", lambda names, fetcher: path)
    return path


def test_all_filters_are_the_brutus_filter_lists_with_known_sources():
    lists = FILTERS + filters.galex + filters.gaia_dr3 + filters.lsst
    lists += filters.euclid + filters.roman + filters.irac + filters.miri
    lists += filters.hst + filters.nircam
    assert ALL_FILTERS == lists and len(set(lists)) == len(lists)
    assert sorted(_build_filters.SVO_IDS) == sorted(ALL_FILTERS)
    assert all(sys in ("AB", "Vega") for _, sys in _build_filters.SVO_IDS.values())
    assert all(re.fullmatch(r"[A-Za-z0-9_]+", name) for name in ALL_FILTERS)


def test_votable_parameters_and_curve_are_parsed():
    params, wave, trans = _build_filters._parse_votable(VOTABLE)
    assert params["DetectorType"] == "0" and params["MagSys"] == "Vega"
    np.testing.assert_array_equal(wave, [20000, 21000, 22000])
    np.testing.assert_array_equal(trans, [0.0, 0.9, 0.0])


def test_written_file_returns_the_downloaded_curve(fake_svo, stored):
    _build_filters.write_filter_file(stored, names=["2MASS_Ks"])
    assert fake_svo == [f"{_build_filters.SVO_FPS_URL}?PhotCalID=2MASS/2MASS.Ks/Vega"]
    (f,) = load_filters(["2MASS_Ks"])
    assert (f.name, f.mag_sys, f.detector) == ("2MASS_Ks", "Vega", "energy")
    np.testing.assert_array_equal(f.transmission, [0.0, 0.9, 0.0])
    np.testing.assert_array_equal(load_vega()[0], [1e3, 1e6])
    with h5py.File(stored, "r") as h:
        assert h["filters/2MASS_Ks"].attrs["source"].endswith("2MASS/2MASS.Ks")
    assert len(fake_svo) == 1  # loading never downloads


def test_unknown_filter_name_raises(stored):
    with pytest.raises(ValueError, match="not brutus filters"):
        load_filters(["NIRCam_F200W"])


def test_filter_missing_from_the_file_raises(fake_svo, stored):
    _build_filters.write_filter_file(stored, names=["2MASS_Ks"])
    with pytest.raises(ValueError, match="outdated"):
        load_filters(["2MASS_H"])


def test_unexpected_svo_calibration_raises(fake_svo):
    # the fake service answers in Vega; PS_g must come back in AB
    with pytest.raises(ValueError, match="unexpected SVO calibration"):
        _build_filters.download_curve("PS_g")


@pytest.mark.parametrize(
    "fetch, option",
    [
        (fetch_nns, "c3k_v1.3"),
        (fetch_nns, "c3k_v1.3_r2000"),
    ],
)
def test_files_in_development_cannot_be_fetched_yet(fetch, option, tmp_path):
    with pytest.raises(NotImplementedError, match="not hosted yet"):
        fetch(option, target_dir=tmp_path)


def test_hosted_filters_and_models_have_urls_and_sha256_hashes():
    from brutus.data.download import _NOT_HOSTED, strato

    for fname in (
        "filters_v1.h5",
        "spherex_filters_v1.h5",
        "nn_bosz2024.h5",
        "bosz2024_r2000.h5",
        "PARSEC_2.0_EEPtrk_rot0.00.h5",
        "cal_parsec_v2.0_open_stitch_r2000.h5",
        "corrections_parsec_v2.0_open_stitch_r2000.h5",
        "offsets_parsec_v2.0_open_stitch_r2000.txt",
    ):
        assert fname not in _NOT_HOSTED
        assert fname in strato.urls
        assert len(strato.registry[fname]) == 64


def test_default_network_rejects_filters_it_was_not_trained_on():
    from brutus.core.neural_nets import FastNNPredictor

    nnfile = requires_data("nn_c3k.h5")
    with pytest.raises(ValueError, match="are not in"):
        FastNNPredictor(filters=["PS_g", "LSST_u"], nnfile=nnfile, verbose=False)


def test_stored_file_holds_every_brutus_filter_and_vega():
    with h5py.File(requires_data(loader.FILTER_FILE), "r") as f:
        assert set(ALL_FILTERS) <= set(f["filters"])
    for filt in load_filters(ALL_FILTERS):
        assert filt.mag_sys == _build_filters.SVO_IDS[filt.name][1]
        assert filt.detector in ("photon", "energy")
        assert np.all(np.diff(filt.wavelength) > 0)
        assert np.all(np.isfinite(filt.transmission)) and filt.transmission.max() > 0
    wave, flux = load_vega()
    assert wave[0] < 1000 and wave[-1] > 1e6 and np.all(flux >= 0)


@pytest.mark.skipif(not CHECK_SOURCES, reason="set BRUTUS_CHECK_SOURCES=1")
def test_stored_curves_match_svo():
    requires_data(loader.FILTER_FILE)
    for filt in load_filters(ALL_FILTERS):
        wave, trans, detector = _build_filters.download_curve(filt.name)
        assert filt.detector == detector, filt.name
        np.testing.assert_array_equal(filt.wavelength, wave)
        np.testing.assert_array_equal(filt.transmission, trans)


@pytest.mark.skipif(not CHECK_SOURCES, reason="set BRUTUS_CHECK_SOURCES=1")
def test_stored_vega_spectrum_matches_calspec():
    requires_data(loader.FILTER_FILE)
    for stored, source in zip(load_vega(), _build_filters.download_vega()):
        np.testing.assert_array_equal(stored, source)
