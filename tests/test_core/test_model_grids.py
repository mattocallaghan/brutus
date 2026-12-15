#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""MIST v1.2 (vvcrit0.4), MIST v2.5, and PARSEC v2.0 track and isochrone files load in brutus and agree with each other."""

import h5py
import numpy as np
import pytest
from conftest import requires_data

from brutus.core import EEPTracks, Isochrone
from brutus.data.download import _ISOS, _NOT_HOSTED, _TRACKS, strato

# (track file, isochrone file, model_set, [a/Fe] values)
GRIDS = [
    ("MIST_1.2_EEPtrk_vvcrit0.4.h5", "MIST_1.2_iso_vvcrit0.4.h5", "MIST", 1),
    ("MIST_2.5_EEPtrk_vvcrit0.0.h5", "MIST_2.5_iso_vvcrit0.0.h5", "MIST v2.5", 5),
    ("MIST_2.5_EEPtrk_vvcrit0.4.h5", "MIST_2.5_iso_vvcrit0.4.h5", "MIST v2.5", 5),
    ("PARSEC_2.0_EEPtrk_rot0.00.h5", "PARSEC_2.0_iso_rot0.00.h5", "PARSEC v2.0", 1),
    ("PARSEC_2.0_EEPtrk_rot0.60.h5", "PARSEC_2.0_iso_rot0.60.h5", "PARSEC v2.0", 1),
]
PRED = ["loga", "logl", "logt", "logg", "feh_surf", "afe_surf"]


@pytest.mark.parametrize(
    "name",
    [
        "MIST",
        "MIST_1.2_vvcrit0.4",
        "MIST_2.5_vvcrit0.0",
        "MIST_2.5_vvcrit0.4",
        "PARSEC",
        "PARSEC_2.0_rot0.00",
        "PARSEC_2.0_rot0.99",
    ],
)
def test_registered_model_grids_have_download_urls_and_sha256_hashes(name):
    for mapping in (_ISOS, _TRACKS):
        fname = mapping[name]
        assert fname not in _NOT_HOSTED
        assert fname in strato.urls
        assert len(strato.registry[fname]) == 64


@pytest.mark.slow
@pytest.mark.parametrize("trk,iso,model_set,n_afe", GRIDS)
def test_grid_files_load_and_isochrones_agree_with_tracks(trk, iso, model_set, n_afe):
    """Track and isochrone files load with their model_set and agree on age, Teff, and L."""
    tracks = EEPTracks(
        mistfile=requires_data(trk), predictions=PRED, verbose=False, use_cache=False
    )
    isos = Isochrone(mistfile=requires_data(iso), verbose=False)
    assert tracks.model_set == isos.model_set == model_set
    assert len(tracks.gridpoints["afe"]) == len(isos.afe_u) == n_afe
    assert tracks.gridpoints["mini"].min() <= 0.101

    afe = isos.afe_u[len(isos.afe_u) // 2]
    dev = {"loga": [], "logt": [], "logl": []}
    for feh in (-1.0, 0.0):
        for loga in (8.5, 9.5):
            p = isos.get_predictions(feh=feh, afe=afe, loga=loga, apply_corr=False)
            ok = np.isfinite(p[:, 0]) & (isos.eep_u <= tracks.gridpoints["eep"].max())
            lab = np.column_stack(
                [
                    p[ok, 0],
                    isos.eep_u[ok],
                    np.full(ok.sum(), feh),
                    np.full(ok.sum(), afe),
                ]
            )
            q = tracks.get_predictions(lab, apply_corr=False)
            fin = np.isfinite(q[:, 0])
            dev["loga"].append(np.abs(q[fin, 0] - loga))
            for k in ("logt", "logl"):
                dev[k].append(
                    np.abs(
                        q[fin, PRED.index(k)] - p[ok][fin, isos.predictions.index(k)]
                    )
                )
    for k, v in dev.items():
        assert np.median(np.concatenate(v)) < 2e-3, k


@pytest.mark.slow
@pytest.mark.parametrize(
    "fname", ["PARSEC_2.0_EEPtrk_rot0.00.h5", "PARSEC_2.0_EEPtrk_rot0.60.h5"]
)
def test_parsec_tracks_never_stall_in_age_between_the_tams_and_the_rgb_tip(fname):
    """Every PARSEC v2.0 track's age rises between EEPs 454 and 605 (massive stars included)."""
    with h5py.File(requires_data(fname)) as f:
        for key in (k.decode() for k in f["index"][:]):
            t = f[key][:]
            for m in np.unique(t["initial_mass"]):
                r = t[t["initial_mass"] == m]
                sel = (r["EEP"] >= 454) & (r["EEP"] <= 605)
                if sel.sum() > 1:
                    assert np.all(np.diff(r["log_age"][sel]) > 0), (key, m)


@pytest.mark.slow
@pytest.mark.parametrize(
    "trk", ["MIST_2.5_EEPtrk_vvcrit0.0.h5", "PARSEC_2.0_EEPtrk_rot0.00.h5"]
)
def test_grid_generator_produces_positive_age_weights(trk):
    """GridGenerator produces finite SEDs and positive agewt on MIST v2.5 and PARSEC v2.0 tracks."""
    from brutus.core import GridGenerator
    from brutus.core.neural_nets import FastNNPredictor

    tracks = EEPTracks(mistfile=requires_data(trk), verbose=False, use_cache=False)
    pred = FastNNPredictor(
        filters=["PS_g", "PS_r", "2MASS_Ks"],
        nnfile=requires_data("nn_bosz2024.h5"),
        verbose=False,
    )
    gen = GridGenerator(tracks, verbose=False, predictor=pred)
    gen.make_grid(
        mini_grid=np.array([0.8, 1.0, 1.5]),
        eep_grid=np.array([300.0, 350.0, 400.0]),
        feh_grid=np.array([0.0]),
        afe_grid=np.array([0.0]),
        smf_grid=np.array([0.0]),
        verbose=False,
    )
    ok = gen.grid_sel
    assert ok.any()
    assert np.all(gen.grid_params["agewt"][ok] > 0)


def test_registered_grid_names_resolve_and_report_active_model():
    """EEPTracks and Isochrone accept family defaults and explicit names, and show the active grid in repr."""
    assert _ISOS["MIST"] == _ISOS["MIST_2.5"] == "MIST_2.5_iso_vvcrit0.0.h5"
    assert _TRACKS["MIST"] == _TRACKS["MIST_2.5"] == "MIST_2.5_EEPtrk_vvcrit0.0.h5"
    assert _ISOS["PARSEC"] == _ISOS["PARSEC_2.0"] == "PARSEC_2.0_iso_rot0.00.h5"
    assert _TRACKS["PARSEC"] == _TRACKS["PARSEC_2.0"] == "PARSEC_2.0_EEPtrk_rot0.00.h5"
    requires_data("PARSEC_2.0_iso_rot0.00.h5")
    isos = Isochrone(mistfile="PARSEC", verbose=False)
    assert isos.model_set == "PARSEC v2.0"
    assert isos.mistfile.name == "PARSEC_2.0_iso_rot0.00.h5"
    assert "PARSEC v2.0" in repr(isos) and "PARSEC_2.0_iso_rot0.00.h5" in repr(isos)
