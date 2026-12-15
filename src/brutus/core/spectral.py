"""
Predict stellar photometry in any filter from a stellar spectrum emulator.

`SpectralPredictor` emulates the stellar surface spectrum, reddens it with an
extinction law and integrates it through any filter (`brutus.data.Filter`),
returning bolometric corrections with the `FastNNPredictor` interface. Pass it
to `StarEvolTrack`, `StellarPop` or `GridGenerator` with ``predictor=``.

Zero points go through the same passband integral as the star. The AB
reference is a source of constant f_nu = 3631 Jy, and the Vega reference is
the CALSPEC ``alpha_lyr_stis_011`` spectrum.

Available R = 2000 emulators (see ``SPECTRAL_MODELS``): BOSZ 2024
(``bosz2024_r2000.h5``), MARCS/ATLAS9 BOSZ splits (``marcs_bosz_r2000.h5``,
``atlas9_bosz_r2000.h5``), Castelli & Kurucz 2003 (``atlas9_ck03_r2000.h5``),
PHOENIX NewEra V3 (``phoenix_newera_r2000.h5``), TLUSTY O/B NLTE
(``tlusty_ob_r2000.h5``), the open-source composite
(``open_stitch_r2000.h5``), and C3K v1.3 (``c3k_v1.3_r2000.h5``). A list of
emulator files covers each star with the first emulator whose training grid
contains it.
"""

import os
import sys
from pathlib import Path

import numpy as np

from ..data.filters import FILTERS
from .neural_nets import FastNNPredictor

__all__ = [
    "SPECTRAL_MODELS",
    "SpectralPredictor",
    "SpectrumEmulator",
    "g23",
    "passband_weights",
    "planck_mag",
    "zero_point_counts",
]

C_ANGSTROM = 2.99792458e18  # speed of light [A / s]
AB_FNU = 3631e-23  # AB zero point [erg s^-1 cm^-2 Hz^-1]
H_PLANCK = 6.62607015e-27  # Planck constant [erg s]
C_CGS = 2.99792458e10  # speed of light [cm / s]
K_BOLTZ = 1.380649e-16  # Boltzmann constant [erg / K]
_PLANCK_LN_C1 = float(np.log(2.0 * np.pi * H_PLANCK * C_CGS**2 * 1e-8))
_PLANCK_C2_A = float(H_PLANCK * C_CGS / K_BOLTZ * 1e8)  # hc / k_B [A K]
_K_LN = -0.4 * np.log(10.0)


def planck_mag(wave, teff):
    """
    Blackbody surface flux in magnitude units: ``-2.5 log10(pi B_lambda)``.

    Uses exact SI/IAU constants so ``int_0^inf pi B_lambda dlambda = sigma Teff^4``
    with surface flux in ``erg s^-1 cm^-2 A^-1``.

    Parameters
    ----------
    wave : array_like of shape (Npix,)
        Vacuum wavelengths [Angstrom].
    teff : array_like of shape (N,)
        Effective temperatures [K].

    Returns
    -------
    m_bb : numpy.ndarray of shape (N, Npix)
        Blackbody magnitude ``-2.5 log10(pi B_lambda(wave, teff))``.
    """
    wave = np.asarray(wave, dtype=np.float64)
    teff = np.atleast_1d(np.asarray(teff, dtype=np.float64))
    x = (_PLANCK_C2_A / wave)[None, :] / teff[:, None]
    # For x >= 38, log1p(-exp(-x)) == 0 to float64 machine precision (< 3e-17).
    log_denom = x.copy()
    mask = x < 38.0
    if np.any(mask):
        xm = x[mask]
        log_denom[mask] = xm + np.log1p(-np.exp(-xm))
    ln_piB = (_PLANCK_LN_C1 - 5.0 * np.log(wave * 1e-8))[None, :] - log_denom
    return (-2.5 / np.log(10.0)) * ln_piB


def _physics_features(logt, logg, feh, afe, mode="basic"):
    """Build MLP input feature matrix for `SpectrumEmulator`."""
    logt, logg, feh, afe = np.broadcast_arrays(logt, logg, feh, afe)
    logt = np.asarray(logt, dtype=np.float64)
    logg = np.asarray(logg, dtype=np.float64)
    feh = np.asarray(feh, dtype=np.float64)
    afe = np.asarray(afe, dtype=np.float64)
    theta_eff = 5040.0 / (10.0**logt)
    if mode == "basic":
        return np.column_stack([theta_eff, logt, logg, feh, afe])
    if mode == "physics_v1":
        # Saha H I/H II and H- ionization proxies + Salaris et al. (1993) [M/H]_eff
        saha_h = logg - 2.5 * logt + 13.6 * theta_eff
        saha_hm = logg - 2.5 * logt + 0.754 * theta_eff
        mh_eff = feh + np.log10(0.638 * (10.0**afe) + 0.362)
        return np.column_stack(
            [theta_eff, logt, logg, feh, afe, saha_h, saha_hm, mh_eff]
        )
    raise ValueError(f"Unknown SpectrumEmulator feature_mode: {mode!r}")


def passband_weights(wave, filters):
    """
    Passband integration weights on a fixed wavelength grid.

    Parameters
    ----------
    wave : numpy.ndarray of shape (Npix,)
        Increasing vacuum wavelengths of the spectra [Angstrom].
    filters : sequence of `brutus.data.Filter`
        Passbands. Each must lie inside `wave` where it transmits.

    Returns
    -------
    W : numpy.ndarray of shape (Npix, Nfilt)
        ``F_lambda @ W`` is each filter's trapezoid-rule integral of
        F_lambda (times lambda for photon-counting detectors).

    Raises
    ------
    ValueError
        If a filter transmits outside `wave`.
    """
    wave = np.asarray(wave, dtype=float)
    edges = np.concatenate([[wave[0]], 0.5 * (wave[1:] + wave[:-1]), [wave[-1]]])
    dlam = np.diff(edges)  # trapezoid rule weights
    W = np.empty((wave.size, len(filters)))
    for j, f in enumerate(filters):
        lit = f.wavelength[f.transmission > 0]
        if lit.min() < wave[0] or lit.max() > wave[-1]:
            raise ValueError(
                f"filter {f.name} ({lit.min():.0f}-{lit.max():.0f} A) extends "
                f"beyond the spectrum ({wave[0]:.0f}-{wave[-1]:.0f} A)"
            )
        T = np.interp(wave, f.wavelength, f.transmission, left=0.0, right=0.0)
        W[:, j] = T * dlam * (wave if f.detector == "photon" else 1.0)
    return W


def zero_point_counts(wave, filters):
    """
    Passband integrals of each filter's zero-point source.

    AB filters integrate f_nu = 3631 Jy on `wave` (the grid the star is
    integrated on); Vega filters integrate the CALSPEC Vega spectrum on its
    own grid.

    Parameters
    ----------
    wave : numpy.ndarray of shape (Npix,)
        Wavelength grid of the model spectra [Angstrom].
    filters : sequence of `brutus.data.Filter`

    Returns
    -------
    zp : numpy.ndarray of shape (Nfilt,)
        Zero-point counts, in the units of ``F_lambda @ passband_weights``.
    """
    from ..data.loader import load_vega

    wave = np.asarray(wave, dtype=float)
    zp = (AB_FNU * C_ANGSTROM / wave**2) @ passband_weights(wave, filters)
    vega = [j for j, f in enumerate(filters) if f.mag_sys == "Vega"]
    if vega:
        vw, vf = load_vega()
        zp[vega] = vf @ passband_weights(vw, [filters[j] for j in vega])
    return zp


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _drude(x, amp, x0, fwhm):
    return amp * (fwhm / x0) ** 2 / ((x / x0 - x0 / x) ** 2 + (fwhm / x0) ** 2)


def _modified_drude(lam, amp, lam0, fwhm, asym):
    g = 2.0 * fwhm / (1.0 + np.exp(asym * (lam - lam0)))
    return amp * (g / lam0) ** 2 / ((lam / lam0 - lam0 / lam) ** 2 + (g / lam0) ** 2)


def _g23_ir(x, p):
    lam = 1.0 / x
    scale, a1, a2, swave, swidth = p[:5]
    pow1 = scale * lam**-a1
    pow2 = scale * swave ** (a2 - a1) * lam**-a2
    w = _smoothstep(lam, swave - swidth / 2, swave + swidth / 2)
    return (
        pow1 * (1 - w)
        + pow2 * w
        + _modified_drude(lam, *p[5:9])
        + _modified_drude(lam, *p[9:13])
    )


def _g23_opt(x, p):
    poly = np.polynomial.polynomial.polyval(x, p[:5])
    return poly + sum(_drude(x, *p[k : k + 3]) for k in (5, 8, 11))


def _g23_uv(x, p):
    c1, c2, c3, c4, x0, gamma = p
    y = c1 + c2 * x + c3 * x**2 / ((x**2 - x0**2) ** 2 + x**2 * gamma**2)
    return y + np.where(
        x >= 5.9, c4 * (0.5392 * (x - 5.9) ** 2 + 0.05644 * (x - 5.9) ** 3), 0.0
    )


# fmt: off
_G23 = {  # Gordon et al. (2023) coefficients, as in dust_extinction 1.x
    "ir_a": [0.38526, 1.68467, 0.78791, 4.30578, 4.78338, 0.06652, 9.8434,
             2.21205, -0.24703, 0.0267, 19.58294, 17.0, -0.27],
    "opt_a": [-0.35848, 0.7122, 0.08746, -0.05403, 0.00674, 0.03893, 2.288,
              0.243, 0.02965, 2.054, 0.179, 0.01747, 1.587, 0.243],
    "opt_b": [0.12354, -2.68335, 2.01901, -0.39299, 0.03355, 0.18453, 2.288,
              0.243, 0.19728, 2.054, 0.179, 0.1713, 1.587, 0.243],
    "uv_a": [0.81297, 0.2775, 1.06295, 0.11303, 4.60, 0.99],
    "uv_b": [-2.97868, 1.89808, 3.10334, 0.65484, 4.60, 0.99],
}
# fmt: on
G23_RV_RANGE = (2.3, 5.6)


def g23(wave, rv):
    """
    Gordon et al. (2023) Milky Way extinction curve, A(lambda) / A(V).

    Includes the 0.9854 renormalisation to HST/STIS of Gordon et al. (2023),
    so A(5500 A) / A(V) = 0.9985 at R(V) = 3.1.

    Parameters
    ----------
    wave : numpy.ndarray
        Vacuum wavelengths [Angstrom], within 912 A - 32 micron.
    rv : float
        R(V) = A(V) / E(B-V), within 2.3 - 5.6.

    Returns
    -------
    k : numpy.ndarray
        A(lambda) / A(V) at `wave`.

    Raises
    ------
    ValueError
        If `wave` or `rv` is outside the range above.
    """
    x = 1e4 / np.asarray(wave, dtype=float)  # inverse micron
    if np.any(x < 1.0 / 32.0) or np.any(x > 1.0 / 0.0912):
        raise ValueError("G23 is defined for 912 A - 32 micron")
    if not G23_RV_RANGE[0] <= rv <= G23_RV_RANGE[1]:
        raise ValueError(f"G23 is defined for R(V) in {G23_RV_RANGE}")
    lam = 1.0 / x  # micron
    p = _G23
    # each regime's (a, b) everywhere; pick by wavelength, then blend the joins
    ir = (_g23_ir(x, p["ir_a"]), -1.01251 * x**1.06099)
    opt = (_g23_opt(x, p["opt_a"]), _g23_opt(x, p["opt_b"]))
    uv = (_g23_uv(x, p["uv_a"]), _g23_uv(x, p["uv_b"]))
    w_ir = _smoothstep(lam, 0.9, 1.1)  # optical -> IR over 0.9 - 1.1 micron
    w_opt = _smoothstep(lam, 0.3, 0.33)  # UV -> optical over 0.30 - 0.33 micron
    a, b = (
        np.where(
            lam < 0.33,
            (1 - w_opt) * u + w_opt * o,
            (1 - w_ir) * o + w_ir * r,
        )
        for u, o, r in zip(uv, opt, ir)
    )
    return (a + b * (1.0 / rv - 1.0 / 3.1)) / 0.9854


L0_ERG_S = 3.0128e35  # IAU 2015 B2 zero point of M_bol [erg / s]
SIGMA_SB = 5.670374419e-5  # Stefan-Boltzmann constant [erg s^-1 cm^-2 K^-4]
TEN_PC_CM = 3.0856775814913673e19
DEFAULT_SPECTRAL_MODEL = "open_stitch_r2000.h5"
SPECTRAL_MODELS = {  # brutus name -> emulator file
    "bosz2024_r2000": "bosz2024_r2000.h5",
    "marcs_bosz_r2000": "marcs_bosz_r2000.h5",
    "atlas9_bosz_r2000": "atlas9_bosz_r2000.h5",
    "atlas9_ck03_r2000": "atlas9_ck03_r2000.h5",
    "phoenix_newera_r2000": "phoenix_newera_r2000.h5",
    "tlusty_ob_r2000": "tlusty_ob_r2000.h5",
    "open_stitch_r2000": "open_stitch_r2000.h5",
    "c3k_v1.3_r2000": "c3k_v1.3_r2000.h5",
}
_CHUNK = 1024  # stars per batch in `SpectralPredictor.nneval` (spectra are large)


class SpectrumEmulator:
    """
    Neural emulator of stellar surface spectra (NumPy inference).

    An MLP maps stellar parameters (and optional physics features) to the
    magnitude at 550 nm and principal-component coefficients of the spectral
    shape (optionally relative to a Planck blackbody baseline);
    ``F_lambda = 10^(-0.4 m)`` is the surface flux [erg s^-1 cm^-2 A^-1]
    (its normalisation is the file's ``normalisation`` attribute).

    The network is trained only on the model grid's stars, which do not fill
    a box in (log Teff, log g, [Fe/H][, [alpha/Fe]]): `in_domain` is True only
    where every grid node that carries multilinear-interpolation weight at
    theta is a grid star. [alpha/Fe] is a domain axis only for grids that
    vary it (``nodes_afe``); otherwise it must be 0.

    Parameters
    ----------
    path : str or Path
        HDF5 model file (see ``DEFAULT_SPECTRAL_MODEL``).
    """

    def __init__(self, path):
        import h5py

        with h5py.File(path, "r") as f:
            g = {k: np.asarray(f[k][()]) for k in f}
            g = {k: v.astype(float) if v.dtype.kind == "f" else v for k, v in g.items()}
            self.attrs = {k: v for k, v in f.attrs.items()}
        self.wave = g.pop("wavelength")
        self.layers = [(g[f"w{i}"], g[f"b{i}"]) for i in range(int(g["n_layers"]))]
        for k in ("wM", "bM", "wc", "bc", "f_mu", "f_sd", "M_mu", "M_sd", "s_mu"):
            setattr(self, k, g[k])
        self.V, self.c_sd, self.i550 = g["V"], g["c_sd"], int(g["i550"])
        self.baseline = str(self.attrs.get("baseline", "none"))
        self.feature_mode = str(self.attrs.get("feature_mode", "basic"))
        self.nodes = [g["nodes_logt"], g["nodes_logg"], g["nodes_feh"]]
        self.has_afe = "nodes_afe" in g
        if self.has_afe:
            self.nodes.append(g["nodes_afe"])
        self.occupied = g["occupied"].astype(bool)
        # node matching (float round-off)
        self.tol = np.array([2e-4, 1e-3, 1e-3, 1e-3])[: len(self.nodes)]

    def in_domain(self, logt, logg, feh, afe=0.0):
        """
        Check which stellar parameters the emulator's training grid supports.

        Parameters
        ----------
        logt, logg, feh : array_like of shape (N,)
            log10 Teff [K], log10 g [cgs] and [Fe/H].
        afe : float or array_like of shape (N,), optional
            [alpha/Fe]. Default 0.

        Returns
        -------
        inside : numpy.ndarray of bool, shape (N,)
            True where every grid star that the interpolation uses exists.
        """
        cols = np.broadcast_arrays(*np.atleast_1d(logt, logg, feh, afe))
        theta = np.column_stack(cols[: len(self.nodes)]).astype(float)
        inside = np.ones(len(theta), dtype=bool)
        if not self.has_afe:
            inside &= cols[3] == 0
        lo, t = [], []
        for j, (u, tol) in enumerate(zip(self.nodes, self.tol)):
            x = theta[:, j]
            inside &= (x >= u[0] - tol) & (x <= u[-1] + tol)
            xc = np.clip(x, u[0], u[-1])
            i = np.clip(np.searchsorted(u, xc, side="right") - 1, 0, len(u) - 2)
            w = (xc - u[i]) / (u[i + 1] - u[i])
            w = np.where(np.abs(xc - u[i]) <= tol, 0.0, w)
            w = np.where(np.abs(xc - u[i + 1]) <= tol, 1.0, w)
            lo.append(i)
            t.append(w)
        nd = len(self.nodes)
        for corner in range(2**nd):  # every corner with weight > 0 must be a grid star
            bits = [(corner >> j) & 1 for j in range(nd)]
            weight = np.prod([t[j] if b else 1 - t[j] for j, b in enumerate(bits)], 0)
            occ = self.occupied[tuple(lo[j] + b for j, b in enumerate(bits))]
            inside &= occ | (weight <= 1e-12)
        return inside

    def flux(self, logt, logg, feh, afe=0.0, pix_idx=None):
        """
        Emulate the stellar surface spectrum.

        Parameters
        ----------
        logt, logg, feh : array_like of shape (N,)
            log10 Teff [K], log10 g [cgs] and [Fe/H].
        afe : float or array_like of shape (N,), optional
            [alpha/Fe]. Default 0.
        pix_idx : array_like of int, optional
            Optional subset of wavelength pixel indices to evaluate.

        Returns
        -------
        flux : numpy.ndarray of shape (N, Npix)
            Surface F_lambda [erg s^-1 cm^-2 A^-1] on `wave` (or `wave[pix_idx]`).
        """
        logt = np.atleast_1d(np.asarray(logt, dtype=float))
        feats = _physics_features(logt, logg, feh, afe, mode=self.feature_mode)
        # an input that never varied in training is held at its training value
        h = np.where(self.f_sd > 1e-4, (feats - self.f_mu) / self.f_sd, 0.0)
        for w, b in self.layers:
            h = h @ w.T + b
            h = h / (1.0 + np.exp(-h))  # SiLU
        M = self.M_mu + self.M_sd * (h @ self.wM.T + self.bM)
        c = self.c_sd * (h @ self.wc.T + self.bc)
        s550 = self.s_mu[self.i550] + c @ self.V[:, self.i550 : self.i550 + 1]
        if pix_idx is None:
            s = self.s_mu + c @ self.V
            m = M + s - s550
            if self.baseline == "planck":
                m = m + planck_mag(self.wave, 10.0 ** feats[:, 1])
        else:
            s = self.s_mu[pix_idx] + c @ self.V[:, pix_idx]
            m = M + s - s550
            if self.baseline == "planck":
                m = m + planck_mag(self.wave[pix_idx], 10.0 ** feats[:, 1])
        return np.exp(_K_LN * m)


class SpectralPredictor(FastNNPredictor):
    """
    Bolometric corrections from a spectrum emulator, any filters and any
    extinction law, with the `FastNNPredictor` interface.

    For each star the emulated surface spectrum is reddened,
    ``F_lambda * 10^(-0.4 A_V k(lambda; R_V))``, integrated through each
    passband, and converted to a bolometric correction in the filter's
    system: BC = 2.5 log10[counts * L0 / (4 pi (10 pc)^2 sigma Teff^4 zp)].
    The model spectra are normalised to sigma Teff^4 (except native-flux
    grids such as PHOENIX), so the BCs are consistent with the luminosity
    brutus takes from the isochrones.

    Inputs outside the emulator's training domain (including [alpha/Fe] != 0
    for a model without alpha enhancement) or outside the extinction law's
    range return NaN: there is no extrapolation or fallback.

    Parameters
    ----------
    filters : list of str or `brutus.data.Filter`, optional
        brutus filter names (from `brutus.data.filters.ALL_FILTERS`, whose
        curves brutus stores) or `brutus.data.Filter` objects for other
        curves. Default: `brutus.data.filters.FILTERS`.
    modelfile : str, Path or sequence of them, optional
        Emulator file, or files: each star is computed by the first emulator
        whose training grid contains it (e.g. PHOENIX for cool stars, then
        BOSZ, then TLUSTY for O and B stars). A name in ``SPECTRAL_MODELS``
        is looked up like the neural network files (``data/DATAFILES`` or the
        data cache). Default: ``DEFAULT_SPECTRAL_MODEL``.
    law : callable, optional
        ``law(wave_angstrom, rv) -> A(lambda) / A(V)``. Default `g23`.
    rv_range : tuple of float, optional
        Valid R(V) range of `law`. Default ``G23_RV_RANGE``.
    verbose : bool, optional
        Print the emulator's status. Default True.
    use_pregrid : bool, optional
        Use a pre-gridded ``(A_V, 1/R_V)`` passband-integral table with cubic
        Hermite / Lagrange interpolation when a batch contains more than 12
        distinct ``(A_V, R_V)`` pairs (sub-mmag accuracy, ~6-10x faster).
        Default True.
    pregrid_av_max : float, optional
        Maximum ``A_V`` covered by the pre-gridded extinction table; higher
        values fall back to exact pixel-by-pixel reddening. Default 6.5.

    Raises
    ------
    ValueError
        If `law` is given without `rv_range`, or a filter transmits outside
        the emulator's wavelength grid.

    Notes
    -----
    The spectral emulators are not empirically calibrated yet (brutus warns
    and applies no empirical corrections). Where two emulators of a list
    meet, the SEDs can step by their model-to-model difference.
    """

    def __init__(
        self,
        filters=None,
        modelfile=None,
        law=g23,
        rv_range=None,
        verbose=True,
        use_pregrid=True,
        pregrid_av_max=6.5,
    ):
        from ..data.loader import Filter, find_nn_file, load_filters

        if filters is None:
            filters = FILTERS
        stored = iter(load_filters([f for f in filters if not isinstance(f, Filter)]))
        flist = [f if isinstance(f, Filter) else next(stored) for f in filters]
        if modelfile is None:
            modelfile = DEFAULT_SPECTRAL_MODEL
        files = [modelfile] if isinstance(modelfile, (str, os.PathLike)) else modelfile
        files = [
            (
                find_nn_file(possible_names=(SPECTRAL_MODELS.get(str(m), str(m)),))
                if not os.path.isfile(m)
                else m
            )
            for m in files
        ]
        self.modelfiles = [Path(m) for m in files]
        self.emulators = [SpectrumEmulator(m) for m in files]
        self.emulator = self.emulators[0]
        self.sed_model = "+".join(m.stem for m in self.modelfiles)
        if verbose:
            sys.stderr.write(
                f"Initializing SpectralPredictor ({self.sed_model})...done!\n"
            )
        for m, e in zip(files, self.emulators):
            if verbose and "status" in e.attrs:
                sys.stderr.write(f"Spectral model {m}: {e.attrs['status']}\n")
        self.filters = np.array([f.name for f in flist])
        self.NFILT = len(flist)
        self.W = [passband_weights(e.wave, flist) for e in self.emulators]
        self.zp = [zero_point_counts(e.wave, flist) for e in self.emulators]
        self._active_idx = [np.flatnonzero(np.any(w > 0, axis=1)) for w in self.W]
        self._W_act = [w[idx] for w, idx in zip(self.W, self._active_idx)]
        self._wave_act = [
            e.wave[idx] for e, idx in zip(self.emulators, self._active_idx)
        ]
        self.law = law
        if rv_range is None:
            if law is not g23:
                raise ValueError("rv_range is required for a user-supplied law")
            rv_range = G23_RV_RANGE
        self.rv_range = tuple(float(v) for v in rv_range)
        # box of valid inputs (Teff, log g, [Fe/H], [alpha/Fe], A_V, R_V) over
        # all emulators; their domains inside it are checked in `nneval`
        lo = [[e.nodes[j][0] for e in self.emulators] for j in range(3)]
        hi = [[e.nodes[j][-1] for e in self.emulators] for j in range(3)]
        afe = [e.nodes[3] for e in self.emulators if e.has_afe] or [[0.0]]
        self.xmin = np.array(
            [
                10 ** min(lo[0]),
                min(lo[1]),
                min(lo[2]),
                min(a[0] for a in afe),
                0.0,
                rv_range[0],
            ]
        )
        self.xmax = np.array(
            [
                10 ** max(hi[0]),
                max(hi[1]),
                max(hi[2]),
                max(a[-1] for a in afe),
                np.inf,
                rv_range[1],
            ]
        )
        self._k = {}
        self._w_red_cache = {}
        self.use_pregrid = bool(use_pregrid)
        self.pregrid_av_max = float(pregrid_av_max)
        self._pregrid = {}

    def __repr__(self):
        law_name = getattr(self.law, "__name__", type(self.law).__name__)
        return (
            f"{type(self).__name__}(sed_model={self.sed_model!r}, "
            f"nfilt={self.NFILT}, law={law_name!r})"
        )

    def _get_k_act(self, k, r):
        key = (k, float(r))
        if key not in self._k:
            self._k[key] = self.law(self._wave_act[k], float(r))
        return self._k[key]

    def _get_w_red(self, k, av, rv):
        key = (k, float(av), float(rv))
        if key not in self._w_red_cache:
            if float(av) == 0.0:
                self._w_red_cache[key] = self._W_act[k]
            else:
                k_act = self._get_k_act(k, rv)
                w_red = (10.0 ** (-0.4 * float(av) * k_act))[:, None] * self._W_act[k]
                if len(self._w_red_cache) >= 256:
                    self._w_red_cache.clear()
                self._w_red_cache[key] = w_red
        return self._w_red_cache[key]

    def _get_pregrid(self, k):
        """Build/return pre-gridded extinction-weighted passband integral matrices for emulator `k`."""
        if k not in self._pregrid:
            base_av = np.array([0.0, 0.25, 0.6, 1.1, 1.8, 2.7, 3.8, 5.0, 6.5])
            av_nodes = base_av * (self.pregrid_av_max / base_av[-1])
            rv_lo, rv_hi = self.rv_range
            if rv_hi > rv_lo:
                inv_rv_nodes = np.linspace(1.0 / rv_hi, 1.0 / rv_lo, 4)
            else:
                inv_rv_nodes = np.array([1.0 / rv_lo])
            rv_nodes = 1.0 / inv_rv_nodes
            W_act = self._W_act[k]
            n_pix, n_filt = W_act.shape
            n_av, n_rv = len(av_nodes), len(rv_nodes)
            # Slot 0 is Av=0 (independent of Rv); remaining (n_av-1)*n_rv slots are reddened
            n_slots = 1 + (n_av - 1) * n_rv
            W_grid = np.empty((n_pix, n_slots, n_filt), dtype=np.float64)
            W_grid[:, 0, :] = W_act
            slot = 1
            k_list = [self._get_k_act(k, float(r)) for r in rv_nodes]
            for av in av_nodes[1:]:
                for k_act in k_list:
                    W_grid[:, slot, :] = (10.0 ** (-0.4 * float(av) * k_act))[
                        :, None
                    ] * W_act
                    slot += 1
            if n_rv > 1:
                diff = inv_rv_nodes[:, None] - inv_rv_nodes[None, :]
                np.fill_diagonal(diff, 1.0)
                lagrange_den = np.prod(diff, axis=1)
            else:
                lagrange_den = np.ones(1, dtype=np.float64)
            self._pregrid[k] = dict(
                av_nodes=av_nodes,
                h_av=np.diff(av_nodes),
                inv_rv_nodes=inv_rv_nodes,
                lagrange_den=lagrange_den,
                W_flat=W_grid.reshape(n_pix, n_slots * n_filt),
                n_av=n_av,
                n_rv=n_rv,
            )
        return self._pregrid[k]

    @staticmethod
    def _cubic_slopes_av(y, h):
        """3-point parabolic Hermite derivatives along axis 1 (Av) of shape (S, n_av, n_rv, F)."""
        dy = np.diff(y, axis=1) / h[None, :, None, None]
        d = np.empty_like(y)
        h0 = h[:-1][None, :, None, None]
        h1 = h[1:][None, :, None, None]
        d[:, 1:-1] = (h0 * dy[:, 1:] + h1 * dy[:, :-1]) / (h0 + h1)
        d[:, 0] = ((2.0 * h[0] + h[1]) * dy[:, 0] - h[0] * dy[:, 1]) / (h[0] + h[1])
        d[:, -1] = ((2.0 * h[-1] + h[-2]) * dy[:, -1] - h[-1] * dy[:, -2]) / (
            h[-1] + h[-2]
        )
        return d

    def _bc_pregrid(self, k, spectra_act, stars_teff, star_idx, av, rv):
        """Fast pre-gridded passband-integral evaluation in (Av, 1/Rv)."""
        pg = self._get_pregrid(k)
        n_stars = len(spectra_act)
        n_av, n_rv, n_filt = pg["n_av"], pg["n_rv"], self.NFILT
        C_raw = (spectra_act @ pg["W_flat"]).reshape(
            n_stars, 1 + (n_av - 1) * n_rv, n_filt
        )
        norm_s = L0_ERG_S / (4.0 * np.pi * TEN_PC_CM**2 * SIGMA_SB * stars_teff**4)
        with np.errstate(divide="ignore", invalid="ignore"):
            BC_raw = 2.5 * np.log10(
                C_raw * norm_s[:, None, None] / self.zp[k][None, None, :]
            )
        BC_grid = np.empty((n_stars, n_av, n_rv, n_filt), dtype=np.float64)
        BC_grid[:, 0, :, :] = BC_raw[:, 0:1, :]
        BC_grid[:, 1:, :, :] = BC_raw[:, 1:, :].reshape(n_stars, n_av - 1, n_rv, n_filt)
        dBC = self._cubic_slopes_av(BC_grid, pg["h_av"])

        av_nodes, h_av = pg["av_nodes"], pg["h_av"]
        idx = np.clip(np.searchsorted(av_nodes, av, side="right") - 1, 0, n_av - 2)
        hi = h_av[idx]
        u = (av - av_nodes[idx]) / hi
        u2 = u * u
        u3 = u2 * u
        h00 = (2.0 * u3 - 3.0 * u2 + 1.0)[:, None, None]
        h10 = ((u3 - 2.0 * u2 + u) * hi)[:, None, None]
        h01 = (-2.0 * u3 + 3.0 * u2)[:, None, None]
        h11 = ((u3 - u2) * hi)[:, None, None]

        y0 = BC_grid[star_idx, idx]
        y1 = BC_grid[star_idx, idx + 1]
        d0 = dBC[star_idx, idx]
        d1 = dBC[star_idx, idx + 1]
        bc_rv = h00 * y0 + h10 * d0 + h01 * y1 + h11 * d1  # (M, n_rv, n_filt)

        if n_rv == 1:
            return bc_rv[:, 0, :].T
        inv_r = 1.0 / rv
        inv_nodes = pg["inv_rv_nodes"]
        # 4-node Lagrange cubic weights in 1/Rv
        w_rv = np.empty((len(rv), n_rv), dtype=np.float64)
        for j in range(n_rv):
            prod = np.ones(len(rv), dtype=np.float64)
            for m in range(n_rv):
                if m != j:
                    prod *= inv_r - inv_nodes[m]
            w_rv[:, j] = prod / pg["lagrange_den"][j]
        return np.einsum("mr,mrf->fm", w_rv, bc_rv)

    def nneval(self, x):
        """
        Compute bolometric corrections from the emulated spectrum.

        Parameters
        ----------
        x : array_like of shape (6,) or (6, N)
            Teff [K], log g [cgs], [Fe/H], [alpha/Fe], A_V [mag] and R_V.

        Returns
        -------
        bc : numpy.ndarray of shape (Nfilt,) or (Nfilt, N)
            Bolometric corrections [mag]; NaN where the inputs are not
            supported.
        """
        x = np.asarray(x, dtype=float).reshape(6, -1)
        if x.shape[1] > _CHUNK:
            parts = [
                self.nneval(x[:, i : i + _CHUNK]).reshape(self.NFILT, -1)
                for i in range(0, x.shape[1], _CHUNK)
            ]
            return np.squeeze(np.concatenate(parts, axis=1))
        teff, logg, feh, afe, av, rv = x
        bc = np.full((self.NFILT, x.shape[1]), np.nan)
        todo = np.all(np.isfinite(x), axis=0) & (av >= 0)
        todo &= (rv >= self.xmin[5]) & (rv <= self.xmax[5]) & (teff > 0)
        logt = np.log10(np.where(todo, teff, 1.0))
        for k, e in enumerate(self.emulators):  # first emulator that covers a star
            ok = todo & e.in_domain(logt, logg, feh, afe)
            if ok.any():
                bc[:, ok] = self._bc(k, x[:, ok])
                todo &= ~ok
        return np.squeeze(bc)

    def _bc(self, k, x):
        """Bolometric corrections [Nfilt, N] from emulator `k` for inputs inside its domain."""
        e = self.emulators[k]
        teff, logg, feh, afe, av, rv = x
        bc = np.empty((self.NFILT, x.shape[1]))
        # Evaluate spectrum ONCE per distinct star, only on active filter pixels
        stars, star_idx = np.unique(x[:4].T, axis=0, return_inverse=True)
        star_idx = star_idx.ravel()
        spectra_act = e.flux(
            np.log10(stars[:, 0]),
            stars[:, 1],
            stars[:, 2],
            stars[:, 3],
            pix_idx=self._active_idx[k],
        )

        # Group by unique (Av, Rv) pairs; use exact cached W_red when few unique pairs,
        # and the pre-gridded (Av, 1/Rv) passband-integral table for continuous batches.
        ext_pairs, ext_inv = np.unique(
            np.column_stack([av, rv]), axis=0, return_inverse=True
        )
        ext_inv = ext_inv.ravel()
        if self.use_pregrid and len(ext_pairs) > 12:
            in_pg = av <= self.pregrid_av_max
            if np.any(in_pg):
                bc[:, in_pg] = self._bc_pregrid(
                    k, spectra_act, stars[:, 0], star_idx[in_pg], av[in_pg], rv[in_pg]
                )
            if np.all(in_pg):
                return bc
            rem = np.flatnonzero(~in_pg)
            for r in np.unique(rv[rem]):
                k_act = self._get_k_act(k, r)
                c = rem[rv[rem] == r]
                red = spectra_act[star_idx[c]] * 10.0 ** (-0.4 * np.outer(av[c], k_act))
                counts = red @ self._W_act[k]
                norm = L0_ERG_S / (4 * np.pi * TEN_PC_CM**2 * SIGMA_SB * teff[c] ** 4)
                bc[:, c] = (2.5 * np.log10(counts * norm[:, None] / self.zp[k])).T
            return bc

        for p_idx, (av_val, rv_val) in enumerate(ext_pairs):
            c = np.flatnonzero(ext_inv == p_idx)
            w_red = self._get_w_red(k, av_val, rv_val)
            counts = spectra_act[star_idx[c]] @ w_red
            norm = L0_ERG_S / (4 * np.pi * TEN_PC_CM**2 * SIGMA_SB * teff[c] ** 4)
            bc[:, c] = (2.5 * np.log10(counts * norm[:, None] / self.zp[k])).T
        return bc
