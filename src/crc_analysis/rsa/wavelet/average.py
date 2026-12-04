"""Frequency profiles, ridges and respiratory-band medians of RR wavelet power."""

import numpy as np

PACED_BAND_HALF_WIDTH_HZ = 0.03


def _as_power(rsa: np.ndarray) -> np.ndarray:
    """Accept complex coefficients or an already computed nonnegative power map."""
    values = np.asarray(rsa)
    if np.iscomplexobj(values):
        values = np.abs(values) ** 2
    values = np.asarray(values, dtype=float)
    if np.any(values[np.isfinite(values)] < 0):
        raise ValueError("Real RSA input must contain wavelet power.")
    return np.where(np.isfinite(values), values, np.nan)


def calculate_median_rsa(
    rsa: np.ndarray,
    wct: np.ndarray | None = None,
    freqs: np.ndarray | None = None,
    resp_freq: float | None = None,
    coi: np.ndarray | None = None,
) -> tuple:
    """
    Collapse a Resp-HRV representation calculated with wavelet transform into
    frequency and respiratory-band summaries. Pass freqs and resp_freq in Hz
    by keyword. Returns mean power per frequency, median power per timestamp
    within target ±0.05 Hz (lower bound at least 0.04 Hz), optional median
    coherence, and band metadata. Optional coi masks the median traces where
    the complete band exceeds the reliable period. WCT is accepted for callers
    with a separate coherence map and is unnecessary for RR-only analysis.


    """

    # Convert inputs before validating dimensions and frequency/time alignment.
    rsa = _as_power(rsa)
    if wct is not None:
        wct = np.asarray(wct, dtype=float)
    freqs = np.asarray(freqs, dtype=float).ravel()

    # Require one coherent time-frequency grid for RSA and WCT.
    if rsa.ndim != 2:
        raise ValueError("rsa must be a 2D array.")
    if freqs.ndim != 1:
        raise ValueError("freqs must be a 1D array.")
    if len(freqs) != rsa.shape[0]:
        raise ValueError("Length of freqs must match the number of rows in rsa.")
    if wct is not None and wct.shape != rsa.shape:
        raise ValueError("wct must have the same shape as rsa.")
    if not np.isfinite(freqs).all() or np.any(freqs <= 0):
        raise ValueError("freqs must contain finite positive values.")
    if resp_freq is None or not np.isfinite(resp_freq) or resp_freq <= 0:
        raise ValueError("resp_freq must be a finite positive frequency.")

    if coi is None:
        coi_valid = np.ones(rsa.shape[1], dtype=bool)
    else:
        coi = np.asarray(coi, dtype=float).ravel()
        if coi.size != rsa.shape[1]:
            raise ValueError("coi must have one value per time point in rsa.")
        coi_valid = np.isfinite(coi) & (coi > 0)

    # The frequency profile summarizes finite Resp-HRV energy over time.
    valid_counts = np.sum(np.isfinite(rsa), axis=1)
    energy_rsa = np.divide(
        np.nansum(rsa, axis=1),
        valid_counts,
        out=np.full(rsa.shape[0], np.nan, dtype=float),
        where=valid_counts > 0,
    )

    # Use a narrow band around the measured or expected respiration frequency.
    low_freq = [0.04, max(0.04, resp_freq - 0.05)]
    high_freq = [max(0.04, resp_freq - 0.05), resp_freq + 0.05]

    # Identify the wavelet rows included in the HF summary.
    # Include endpoints that differ by one floating-point step after subtraction.
    lower = np.nextafter(high_freq[0], -np.inf)
    upper = np.nextafter(high_freq[1], np.inf)
    freq_indices = np.flatnonzero((freqs >= lower) & (freqs <= upper))

    details = {
        "resp_freq": resp_freq,
        "hf_band": high_freq,
        "lf_band": low_freq,
        "n_hf_frequency_bins": int(len(freq_indices)),
    }

    # A coarse wavelet grid may not contain any requested HF rows.
    if len(freq_indices) == 0:
        return energy_rsa, None, None, details

    # A median across frequency rows is less sensitive to isolated noisy bins. The cone of
    # influence then removes time points where the complete requested band is contaminated.
    coi_boundary_hz = (
        np.divide(
            1.0,
            np.asarray(coi, dtype=float),
            out=np.full_like(np.asarray(coi, dtype=float), np.inf),
            where=np.isfinite(coi) & (coi > 0),
        )
        if coi is not None
        else np.zeros(rsa.shape[1], dtype=float)
    )
    if coi is not None:
        coi_valid &= coi_boundary_hz <= high_freq[0]

    avg_rsa_hf = np.nanmedian(rsa[freq_indices, :], axis=0)
    avg_wct_hf = None
    avg_rsa_hf[~coi_valid] = np.nan
    if wct is not None:
        avg_wct_hf = np.nanmedian(wct[freq_indices, :], axis=0)
        avg_wct_hf[~coi_valid] = np.nan
    details["n_coi_valid"] = int(np.count_nonzero(coi_valid))
    details["coi_valid_fraction"] = float(np.mean(coi_valid))

    return energy_rsa, avg_rsa_hf, avg_wct_hf, details


def calculate_ridge_rsa(
    rsa: np.ndarray,
    freqs: np.ndarray,
    coi: np.ndarray | None,
    resp_freq_band: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return full-grid ridge row indices and mean rsa at each frequency.

    Each time column contributes its strongest finite in-band bin if its Resp-HRV
    reaches 10% of the full map's finite maximum. Missing indices are NaN.
    The cone of influence is shown separately on the plot.
    """

    rsa = _as_power(rsa)
    freqs = np.asarray(freqs, dtype=float)
    band = np.asarray(resp_freq_band, dtype=float)
    if rsa.ndim != 2 or freqs.shape != (rsa.shape[0],):
        raise ValueError("Expected a 2-D RSA map with one frequency per row.")
    if not np.isfinite(freqs).all() or np.any(freqs <= 0):
        raise ValueError("freqs must contain finite positive values.")
    if band.shape != (2,) or not np.isfinite(band).all() or not 0 <= band[0] < band[1]:
        raise ValueError(
            "resp_freq_band must contain two finite increasing bounds in Hz."
        )
    if coi is not None and np.size(coi) != rsa.shape[1]:
        raise ValueError("coi must have one value per time point in rsa.")

    finite = np.isfinite(rsa)
    counts = finite.sum(axis=1)
    energy_rsa = np.divide(
        np.sum(rsa, axis=1, where=finite),
        counts,
        out=np.full(freqs.size, np.nan),
        where=counts > 0,
    )

    ridge_indices = np.full(rsa.shape[1], np.nan)
    band_rows = np.flatnonzero((freqs >= band[0]) & (freqs <= band[1]))
    if band_rows.size and finite.any():
        threshold = 0.1 * np.max(rsa, where=finite, initial=-np.inf)
        band_rsa = np.where(finite[band_rows], rsa[band_rows], -np.inf)
        peak_rows = band_rsa.argmax(axis=0)
        peak_values = band_rsa[peak_rows, np.arange(rsa.shape[1])]
        keep = (peak_values > 0) & (peak_values >= threshold)
        ridge_indices[keep] = band_rows[peak_rows[keep]]

    return ridge_indices, energy_rsa


def calculate_median_incremental_respfreq(
    rsa: np.ndarray,
    freqs: np.ndarray,
    time_edr: np.ndarray,
    resp_freq: np.ndarray,
) -> np.ndarray:
    """Return the median Resp-HRV in the paced band around each minute's breathing target (±0.03 Hz).

    Supply one target in Hz per minute, e.g. np.arange(6, 19, 2) / 60.
    time_edr is in seconds relative to protocol onset. Each output sample
    summarizes the finite in-band frequency bins in its own RR power column.
    Samples outside the schedule or without finite in-band power receive NaN.
    """

    rsa = _as_power(rsa)
    freqs = np.asarray(freqs, dtype=float)
    time_edr = np.asarray(time_edr, dtype=float)
    resp_freq = np.asarray(resp_freq, dtype=float)
    if (
        freqs.ndim != 1
        or time_edr.ndim != 1
        or rsa.shape != (freqs.size, time_edr.size)
    ):
        raise ValueError(
            "Expected one Resp-HRV row per frequency and one column per timestamp."
        )
    if not np.isfinite(freqs).all() or not np.isfinite(time_edr).all():
        raise ValueError("freqs and time_edr must be finite.")
    if (
        resp_freq.ndim != 1
        or not resp_freq.size
        or not np.all(np.isfinite(resp_freq) & (resp_freq > 0))
    ):
        raise ValueError(
            "resp_freq must contain one positive finite target in Hz per minute."
        )

    median_rsa = np.full(time_edr.shape, np.nan)
    for minute, target_hz in enumerate(resp_freq):
        columns = (time_edr >= 60 * minute) & (time_edr < 60 * (minute + 1))
        rows = (freqs >= target_hz - PACED_BAND_HALF_WIDTH_HZ) & (
            freqs <= target_hz + PACED_BAND_HALF_WIDTH_HZ
        )
        if columns.any() and rows.any():
            values = np.ma.masked_invalid(rsa[np.ix_(rows, columns)])
            median_rsa[columns] = np.ma.median(values, axis=0).filled(np.nan)

    return median_rsa
