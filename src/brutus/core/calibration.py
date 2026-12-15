"""
Pure-NumPy runtime loaders for empirical spectral and evolutionary track calibrations.

Provides two lightweight, opt-in calibration classes loaded from compact HDF5
artifacts (zero PyTorch dependency):

- `SpectralCalibration`: bolometrically zero-mean cubic B-spline pre-passband
  continuum correction ``delta_cont(lambda; theta)``, factorized pre-passband
  model covariance ``Sigma_cont(theta) = diag(d_c^2) + L_c L_c^T`` projectable
  onto *any* photometric passband (including unseen surveys), and pure survey
  passband zero-points ``dm_band``.
- `LocalTrackCorrection`: safeguarded local tensor B-spline evolutionary track
  correction ``(dlogT, dlogR)`` over ``(log10 M_init, EEP, [Fe/H])``, anchored
  exactly to ``(0, 0)`` at the Solar point and smoothly decaying to ``0``
  outside the calibrated mass, EEP, and metallicity range.
"""

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

__all__ = [
    "SpectralCalibration",
    "LocalTrackCorrection",
    "load_track_correction",
]

_K_LN = -0.4 * np.log(10.0)
_LN_PER_MAG = 0.4 * np.log(10.0)


def _sigmoid(x):
    """Numerically stable logistic sigmoid ``1 / (1 + exp(-x))``."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _eval_clamped_bspline(x, knots, degree):
    """Evaluate clamped B-spline basis of shape ``(*x.shape, K)`` via Cox-de Boor."""
    x_arr = np.asarray(x, dtype=np.float64)
    orig_shape = x_arr.shape
    xf = np.clip(x_arr.ravel(), knots[0], knots[-1])
    t = np.asarray(knots, dtype=np.float64)
    p = int(degree)
    n_basis = t.size - p - 1

    b = np.zeros((xf.size, t.size - 1), dtype=np.float64)
    for j in range(t.size - 1):
        if t[j + 1] > t[j]:
            b[:, j] = ((xf >= t[j]) & (xf < t[j + 1])).astype(np.float64)
    at_end = xf >= t[-1]
    if np.any(at_end):
        b[at_end, :] = 0.0
        b[at_end, n_basis - 1] = 1.0

    for r in range(1, p + 1):
        b_next = np.zeros((xf.size, t.size - 1 - r), dtype=np.float64)
        for j in range(t.size - 1 - r):
            d1 = t[j + r] - t[j]
            if d1 > 0.0:
                b_next[:, j] += ((xf - t[j]) / d1) * b[:, j]
            d2 = t[j + r + 1] - t[j + 1]
            if d2 > 0.0:
                b_next[:, j] += ((t[j + r + 1] - xf) / d2) * b[:, j + 1]
        b = b_next

    return b.reshape(*orig_shape, n_basis)


def _build_clamped_bspline_basis(grid_x, anchors_x, degree=3):
    """Build clamped B-spline design matrix ``B (G, K)`` with flat extrapolation."""
    x = np.asarray(grid_x, dtype=np.float64)
    u = np.asarray(anchors_x, dtype=np.float64)
    p = int(degree)
    t = np.concatenate([np.full(p + 1, u[0]), u[1:-1], np.full(p + 1, u[-1])])
    n_basis = t.size - p - 1
    out = np.zeros((x.size, n_basis), dtype=np.float64)
    mid = (x >= u[0]) & (x <= u[-1])
    if np.any(mid):
        out[mid] = _eval_clamped_bspline(x[mid], t, p)
    left = x < u[0]
    right = x > u[-1]
    if np.any(left):
        out[left, 0] = 1.0
    if np.any(right):
        out[right, -1] = 1.0
    return out


class SpectralCalibration:
    """
    Pre-passband empirical spectral continuum calibration and model covariance.

    Operates on surface spectra ``F_lambda`` before passband integration:

    .. math::
        F_{\\rm cal}(\\lambda; \\theta) \\propto F_{\\rm emu}(\\lambda; \\theta)
        \\exp\\left(-0.4 \\ln(10)\\, \\delta_{\\rm cont}(\\lambda; \\theta)\\right),

    renormalized so the bolometric integral
    :math:`\\int F_{\\rm cal}\\,d\\lambda = \\int F_{\\rm emu}\\,d\\lambda` is
    conserved identically (preventing degeneracy with evolutionary radius
    shifts). Because the correction and factorized covariance
    :math:`\\Sigma_{\\rm cont}(\\theta) = \\mathrm{diag}(d_c^2) + L_c L_c^T`
    live in wavelength space, they transfer directly to any photometric
    passband, including filters never seen during calibration.

    Parameters
    ----------
    path : str or Path
        Path to a ``cal_<sed_model>.h5`` spectral calibration file.
    """

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Spectral calibration file '{self.path}' does not exist."
            )
        with h5py.File(self.path, "r") as f:
            self.attrs = {
                k: (v.decode() if isinstance(v, bytes) else v)
                for k, v in f.attrs.items()
            }
            self.sed_model = str(self.attrs.get("sed_model", ""))
            self.model_set = str(self.attrs.get("model_set", ""))
            self.bolometric_zero_mean = bool(
                self.attrs.get("bolometric_zero_mean", True)
            )
            self.degree = int(self.attrs.get("degree", 3))
            self.knots_nm = np.asarray(f["knots_nm"][:], dtype=np.float64)
            self.C_mean = np.asarray(f["C_mean"][:], dtype=np.float64)
            self.log_d0 = np.asarray(f["log_d0"][:], dtype=np.float64)
            self.d_mod = np.asarray(f["d_mod"][:], dtype=np.float64)
            self.L0 = np.asarray(f["L0"][:], dtype=np.float64)
            self.L_mod = np.asarray(f["L_mod"][:], dtype=np.float64)
            raw_filters = f["filter_names"][:]
            self.filter_names = [
                s.decode() if isinstance(s, (bytes, np.bytes_)) else str(s)
                for s in raw_filters
            ]
            self.dm_band = np.asarray(f["dm_band"][:], dtype=np.float64)
            self.sig_band = np.asarray(f["sig_band"][:], dtype=np.float64)

        self.n_atm_basis, self.n_knots = self.C_mean.shape
        self.cov_rank = self.L0.shape[1]
        self._dm_map = dict(zip(self.filter_names, self.dm_band))
        self._sig_map = dict(zip(self.filter_names, self.sig_band))
        self._basis_cache = {}
        self._dlam_cache = {}

    def __repr__(self):
        return (
            f"{type(self).__name__}(sed_model={self.sed_model!r}, "
            f"model_set={self.model_set!r}, n_knots={self.n_knots}, "
            f"cov_rank={self.cov_rank})"
        )

    def _wave_basis(self, wave):
        """Return cached clamped B-spline basis ``(Npix, K_lam)`` for ``wave`` [A]."""
        w = np.asarray(wave, dtype=np.float64)
        key = (w.size, float(w[0]), float(w[-1]), float(w[w.size // 2]))
        if key not in self._basis_cache:
            self._basis_cache[key] = _build_clamped_bspline_basis(
                np.log(w * 0.1), np.log(self.knots_nm), degree=self.degree
            )
            edges = np.concatenate([[w[0]], 0.5 * (w[1:] + w[:-1]), [w[-1]]])
            self._dlam_cache[key] = np.diff(edges)
        return self._basis_cache[key], self._dlam_cache[key]

    def atm_features(self, logt, logg, feh, afe=0.0):
        """
        Smooth bounded atmospheric basis ``[1, z_cool, z_quad, z_logg, z_feh]``.

        Parameters
        ----------
        logt, logg, feh : array_like
            ``log10(Teff / K)``, ``log10(g / cgs)``, and ``[Fe/H]``.
        afe : float or array_like, optional
            ``[alpha/Fe]`` (unused by the current basis, accepted for interface
            uniformity).

        Returns
        -------
        phi : numpy.ndarray of shape ``(..., n_atm_basis)``
        """
        lt, lg, fe, _ = np.broadcast_arrays(
            np.asarray(logt, dtype=np.float64),
            np.asarray(logg, dtype=np.float64),
            np.asarray(feh, dtype=np.float64),
            np.asarray(afe, dtype=np.float64),
        )
        teff = 10.0**lt
        theta_s = (5040.0 / teff - 5040.0 / 5772.0) / 0.45
        z_cool = np.tanh(theta_s)
        z_quad = np.tanh(theta_s**2 - 0.5)
        z_lg = np.tanh((lg - 4.0) / 1.5)
        z_fe = np.tanh(fe / 1.0)
        feats = np.stack([np.ones_like(z_cool), z_cool, z_quad, z_lg, z_fe], axis=-1)
        return feats[..., : self.n_atm_basis]

    def delta_mag(self, wave, logt, logg, feh, afe=0.0):
        """
        Pre-passband continuum magnitude correction ``delta_cont(lambda; theta)``.

        Parameters
        ----------
        wave : numpy.ndarray of shape ``(Npix,)``
            Vacuum wavelength grid [Angstrom].
        logt, logg, feh : array_like
            Stellar atmospheric parameters.
        afe : float or array_like, optional
            ``[alpha/Fe]``. Default is 0.0.

        Returns
        -------
        dmag : numpy.ndarray of shape ``(..., Npix)``
            Continuum correction in magnitudes (clamped to ``[-2, 2]``).
        """
        B, _ = self._wave_basis(wave)
        c_mag = self.atm_features(logt, logg, feh, afe) @ self.C_mean
        return np.clip(c_mag @ B.T, -2.0, 2.0)

    def apply_flux(self, wave, flux, logt, logg, feh, afe=0.0):
        """
        Apply bolometrically conserved spectral calibration to surface flux.

        Parameters
        ----------
        wave : numpy.ndarray of shape ``(Npix,)``
            Vacuum wavelengths [Angstrom].
        flux : numpy.ndarray of shape ``(..., Npix)``
            Unreddened emulated surface flux ``F_lambda``.
        logt, logg, feh : array_like
            Stellar atmospheric parameters matching ``flux.shape[:-1]``.
        afe : float or array_like, optional
            ``[alpha/Fe]``. Default is 0.0.

        Returns
        -------
        flux_cal : numpy.ndarray of shape ``(..., Npix)``
            Calibrated surface flux with identical bolometric integral.
        """
        f64 = np.asarray(flux, dtype=np.float64)
        _, dlam = self._wave_basis(wave)
        dmag = self.delta_mag(wave, logt, logg, feh, afe)
        f_raw = f64 * np.exp(_K_LN * dmag)
        if not self.bolometric_zero_mean:
            return f_raw
        integ_emu = np.sum(f64 * dlam, axis=-1, keepdims=True)
        integ_raw = np.sum(f_raw * dlam, axis=-1, keepdims=True)
        scale = integ_emu / np.maximum(integ_raw, 1e-40)
        return f_raw * scale

    def band_offsets(self, filters):
        """
        Pure survey passband zero-points ``dm_band`` [mag] aligned to ``filters``.

        Unseen or pinned filters receive ``0.0`` mag. These additive model
        magnitude offsets correspond to multiplying observed fluxes by
        ``10^(+0.4 * dm_band)`` (the convention of `brutus.data.load_offsets`).
        """
        return np.array(
            [self._dm_map.get(str(name), 0.0) for name in filters], dtype=np.float64
        )

    def band_floor(self, filters):
        """Per-band non-spectral floor ``sig_band`` [mag] (0.0 for unseen bands)."""
        return np.array(
            [self._sig_map.get(str(name), 0.0) for name in filters], dtype=np.float64
        )

    def cont_cov_factors(self, logt, logg, feh, afe=0.0):
        """
        Return factorized pre-passband covariance components ``(d_c, L_c)`` [mag].

        The spline-space continuum covariance is
        ``Sigma_cont = diag(d_c**2) + L_c @ L_c.T`` in ``mag^2``.

        Returns
        -------
        d_c : numpy.ndarray of shape ``(..., K_lam)``
        L_c : numpy.ndarray of shape ``(..., K_lam, cov_rank)``
        """
        phi_mod = self.atm_features(logt, logg, feh, afe)[..., 1:]
        log_d = self.log_d0 + np.clip(phi_mod @ self.d_mod, -1.5, 1.5)
        d_c = np.exp(np.clip(log_d, np.log(1e-4), np.log(0.3)))
        L_shift = np.einsum("...m,mkr->...kr", phi_mod, self.L_mod)
        L_c = 0.12 * np.tanh((self.L0 + L_shift) / 0.12)
        return d_c, L_c

    def passband_jacobian(self, wave, flux_cal, W_red, counts, active_idx=None):
        """
        Bolometrically conserved passband spline Jacobian ``J_A`` ``(..., Nfilt, K_lam)``.

        Computes ``d(m_b)/d(c_k) = J_A_raw[b, k] - J_bol[k]`` where ``J_A_raw``
        is the reddened passband flux-weighted B-spline average and ``J_bol``
        enforces exact bolometric conservation.
        """
        B_full, dlam = self._wave_basis(wave)
        f64 = np.asarray(flux_cal, dtype=np.float64)
        if active_idx is None:
            B_act = B_full
            f_act = f64
        else:
            B_act = B_full[active_idx]
            f_act = f64[..., active_idx]

        # W_red: (..., P_act, Nfilt) or (P_act, Nfilt)
        if W_red.ndim == 2:
            # Shared extinction matrix across batch
            n_filt = W_red.shape[1]
            wb = (W_red[:, :, None] * B_act[:, None, :]).reshape(
                W_red.shape[0], n_filt * self.n_knots
            )
            num = (f_act @ wb).reshape(*f_act.shape[:-1], n_filt, self.n_knots)
        else:
            # Per-star reddened flux f_red (..., P_act) passed via W_red = W_act?
            # Support per-star W_red of shape (..., P_act, Nfilt)
            f_w = f_act[..., :, None] * W_red
            num = np.einsum("...pb,pk->...bk", f_w, B_act)

        J_raw = num / np.maximum(np.asarray(counts, dtype=np.float64)[..., None], 1e-40)
        if not self.bolometric_zero_mean:
            return J_raw
        f_bol_w = f64 * dlam
        J_bol = (f_bol_w @ B_full) / np.maximum(
            np.sum(f_bol_w, axis=-1, keepdims=True), 1e-40
        )
        return J_raw - J_bol[..., None, :]

    def project_cov(
        self,
        J_A,
        logt,
        logg,
        feh,
        afe=0.0,
        filters=None,
        include_band_floor=False,
        units="mag",
    ):
        """
        Project pre-passband covariance ``Sigma_cont`` into photometric covariance.

        Parameters
        ----------
        J_A : numpy.ndarray of shape ``(..., Nfilt, K_lam)``
            Passband Jacobian from `passband_jacobian`.
        logt, logg, feh : array_like
            Stellar atmospheric parameters matching ``J_A.shape[:-2]``.
        afe : float or array_like, optional
            ``[alpha/Fe]``. Default is 0.0.
        filters : sequence of str, optional
            Filter names (required if ``include_band_floor=True``).
        include_band_floor : bool, optional
            Add per-band non-spectral variance ``sig_band**2`` for calibrated
            bands. Default is False.
        units : {"mag", "rel_flux"}, optional
            Return covariance in ``mag^2`` (``"mag"``, default) or relative
            flux squared ``(dF / F)^2`` (``"rel_flux"``).

        Returns
        -------
        cov : numpy.ndarray of shape ``(..., Nfilt, Nfilt)``
            Full correlated photometric model covariance matrix.
        """
        if units not in ("mag", "rel_flux"):
            raise ValueError(f"units must be 'mag' or 'rel_flux'; got {units!r}")
        scale = 1.0 if units == "mag" else _LN_PER_MAG
        d_c, L_c = self.cont_cov_factors(logt, logg, feh, afe)
        d_s = scale * d_c
        L_s = scale * L_c
        U_diag = J_A * d_s[..., None, :]
        U_low = np.matmul(J_A, L_s)
        cov = np.matmul(U_diag, np.swapaxes(U_diag, -1, -2)) + np.matmul(
            U_low, np.swapaxes(U_low, -1, -2)
        )
        if include_band_floor:
            if filters is None:
                raise ValueError(
                    "filters must be provided when include_band_floor=True"
                )
            floor_var = (scale * self.band_floor(filters)) ** 2
            idx = np.arange(len(filters))
            cov[..., idx, idx] += floor_var
        return cov


class LocalTrackCorrection:
    """
    Safeguarded local tensor B-spline evolutionary track correction.

    Evaluates smooth, locally supported ``(dlogT, dlogR)`` corrections over
    ``(log10 M_init, EEP, [Fe/H])`` with exact ``(0, 0)`` anchoring at the
    Solar point ``(1.0 Msun, EEP=353, [Fe/H]=0)``, smooth outer decay to ``0``
    outside the calibrated domain, and bounded ``max_dex * tanh`` saturation.

    When applied in `EEPTracks.get_predictions` or `Isochrone.get_predictions`,
    uses exact Stefan-Boltzmann consistency (``dlogl = 4*dlogt + 2*dlogr``,
    ``dlogg = -2*dlogr``, ``dlogr`` on ``logr`` when present) whenever
    ``include_teff_in_logl`` is True.

    Parameters
    ----------
    path : str or Path
        Path to a ``corrections_<model_set>_<sed_model>.h5`` file.
    """

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Track correction file '{self.path}' does not exist."
            )
        with h5py.File(self.path, "r") as f:
            self.attrs = {
                k: (v.decode() if isinstance(v, bytes) else v)
                for k, v in f.attrs.items()
            }
            self.model_set = str(self.attrs.get("model_set", ""))
            self.sed_model = str(self.attrs.get("sed_model", ""))
            self.deg_m = int(self.attrs.get("deg_m", 2))
            self.deg_e = int(self.attrs.get("deg_e", 2))
            self.deg_f = int(self.attrs.get("deg_f", 1))
            self.max_dex = float(self.attrs.get("max_dex", 0.05))
            self.feh_lo_decay = float(self.attrs.get("feh_lo_decay", -2.5))
            self.include_teff_in_logl = bool(
                self.attrs.get("include_teff_in_logl", True)
            )
            self.tm = np.asarray(f["tm"][:], dtype=np.float64)
            self.te = np.asarray(f["te"][:], dtype=np.float64)
            self.tf = np.asarray(f["tf"][:], dtype=np.float64)
            self.coef_anchored = np.asarray(f["coef_anchored"][:], dtype=np.float64)

    def __repr__(self):
        return (
            f"{type(self).__name__}(model_set={self.model_set!r}, "
            f"sed_model={self.sed_model!r}, max_dex={self.max_dex:g})"
        )

    def __call__(self, mini, eep, feh, afe=None):
        """
        Compute ``(dlogt, dlogr)`` [dex] at ``(mini, eep, feh)``.

        Non-finite inputs return ``0.0`` without emitting warnings (so NaN
        predictions in `Isochrone` or `EEPTracks` remain NaN untouched).
        """
        m_arr, e_arr, f_arr = np.broadcast_arrays(
            np.asarray(mini, dtype=np.float64),
            np.asarray(eep, dtype=np.float64),
            np.asarray(feh, dtype=np.float64),
        )
        scalar = m_arr.ndim == 0
        finite = np.isfinite(m_arr) & np.isfinite(e_arr) & np.isfinite(f_arr)
        m_s = np.where(finite, m_arr, 1.0)
        e_s = np.where(finite, e_arr, 353.0)
        f_s = np.where(finite, f_arr, 0.0)

        logm = np.log10(np.maximum(m_s, 0.08))
        bm = _eval_clamped_bspline(logm, self.tm, self.deg_m)
        be = _eval_clamped_bspline(e_s, self.te, self.deg_e)
        bf = _eval_clamped_bspline(f_s, self.tf, self.deg_f)

        dt_raw = np.einsum("...i,...j,...k,ijk->...", bm, be, bf, self.coef_anchored[0])
        dr_raw = np.einsum("...i,...j,...k,ijk->...", bm, be, bf, self.coef_anchored[1])

        logm_env = np.log10(np.maximum(m_s, 0.05))
        env_m = _sigmoid((logm_env - (-1.1)) / 0.05) * (
            1.0 - _sigmoid((logm_env - 0.35) / 0.08)
        )
        env_e = _sigmoid((e_s - 180.0) / 15.0) * (1.0 - _sigmoid((e_s - 720.0) / 25.0))
        env_f = _sigmoid((f_s - self.feh_lo_decay) / 0.20) * (
            1.0 - _sigmoid((f_s - 0.55) / 0.15)
        )
        env = env_m * env_e * env_f

        dt = self.max_dex * np.tanh(dt_raw * env / self.max_dex)
        dr = self.max_dex * np.tanh(dr_raw * env / self.max_dex)
        dt = np.where(finite, dt, 0.0)
        dr = np.where(finite, dr, 0.0)
        if scalar:
            return float(dt), float(dr)
        return dt, dr


@lru_cache(maxsize=16)
def load_track_correction(path):
    """Load and cache a `LocalTrackCorrection` from an HDF5 path."""
    return LocalTrackCorrection(str(Path(path).resolve()))
