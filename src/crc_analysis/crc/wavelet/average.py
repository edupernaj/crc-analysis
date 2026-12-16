import numpy as np


PACED_BAND_HALF_WIDTH_HZ = 0.04


def mean_crc_by_frequency(crc: np.ndarray) -> np.ndarray:
    """Average finite CRC values over all timestamps in each frequency row."""
    crc = np.asarray(crc, dtype=float)
    if crc.ndim != 2:
        raise ValueError("crc must be a frequency-by-time array.")
    finite = np.isfinite(crc)
    counts = finite.sum(axis=1)
    return np.divide(
        np.sum(crc, axis=1, where=finite),
        counts,
        out=np.full(crc.shape[0], np.nan),
        where=counts > 0,
    )


def calculate_average(
    crc: np.ndarray,
    wct: np.ndarray,
    freqs: np.ndarray,
    resp_freq: float,
    coi: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    dict,
]:
    """Collapse a CRC time-frequency map into frequency and HF-band summaries.

    The function returns a frequency-wise energy profile and median CRC/WCT traces inside
    a ±0.05-Hz band around the supplied respiratory frequency. When a cone of influence is
    provided, time points are retained only when the complete HF band is outside the
    edge-contaminated region; rejected points are returned as NaN.

    Parameters
    ----------
    crc
        Two-dimensional CRC map with shape (n_freqs, n_time_points).
    wct
        Wavelet coherence matrix aligned to the same time-frequency grid.
    freqs
        Frequency axis of the wavelet coefficients, one value per row of ``crc``.
    resp_freq
        Reference respiratory frequency around which the high-frequency band is chosen.
    coi
        Optional cone-of-influence period in seconds for each time point.

    Returns
    -------
    tuple
        Frequency-wise CRC energy, HF CRC trace, HF WCT trace, and metadata including
        the selected bands and cone-of-influence coverage.
    """
    # Convert inputs before validating dimensions and frequency/time alignment.
    crc = np.asarray(crc, dtype=float)
    wct = np.asarray(wct, dtype=float)
    freqs = np.asarray(freqs, dtype=float).ravel()

    # Require one coherent time-frequency grid for CRC and WCT.
    if crc.ndim != 2:
        raise ValueError("crc must be a 2D array.")
    if freqs.ndim != 1:
        raise ValueError("freqs must be a 1D array.")
    if len(freqs) != crc.shape[0]:
        raise ValueError("Length of freqs must match the number of rows in crc.")
    if wct.shape != crc.shape:
        raise ValueError("wct must have the same shape as crc.")
    if not np.isfinite(freqs).all() or np.any(freqs <= 0):
        raise ValueError("freqs must contain finite positive values.")
    if not np.isfinite(resp_freq) or resp_freq <= 0:
        raise ValueError("resp_freq must be a finite positive frequency.")

    if coi is None:
        coi_valid = np.ones(crc.shape[1], dtype=bool)
    else:
        coi = np.asarray(coi, dtype=float).ravel()
        if coi.size != crc.shape[1]:
            raise ValueError("coi must have one value per time point in crc.")
        coi_valid = np.isfinite(coi) & (coi > 0)

    # The frequency profile summarizes finite CRC energy over time.
    energy_crc = mean_crc_by_frequency(crc)

    # Use a narrow band around the measured or expected respiration frequency.
    low_freq = [0.04, max(0.04, resp_freq - 0.05)]
    high_freq = [max(0.04, resp_freq - 0.05), resp_freq + 0.05]

    # Identify the wavelet rows included in the HF summary.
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
        return energy_crc, None, None, details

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
        else np.zeros(crc.shape[1], dtype=float)
    )
    if coi is not None:
        coi_valid &= coi_boundary_hz <= high_freq[0]

    avg_crc_hf = np.nanmedian(crc[freq_indices, :], axis=0)
    avg_wct_hf = np.nanmedian(wct[freq_indices, :], axis=0)
    avg_crc_hf[~coi_valid] = np.nan
    avg_wct_hf[~coi_valid] = np.nan
    details["n_coi_valid"] = int(np.count_nonzero(coi_valid))
    details["coi_valid_fraction"] = float(np.mean(coi_valid))

    return energy_crc, avg_crc_hf, avg_wct_hf, details


def calculate_ridge(
    crc: np.ndarray,
    freqs: np.ndarray,
    coi: np.ndarray | None,
    resp_freq_band: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return full-grid ridge row indices and mean CRC at each frequency.

    Each time column contributes its strongest finite in-band bin if its CRC
    reaches 15% of the full map's finite maximum. Missing indices are NaN.
    The cone of influence is shown separately on the plot.
    """
    crc = np.asarray(crc, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    band = np.asarray(resp_freq_band, dtype=float)
    if crc.ndim != 2 or freqs.shape != (crc.shape[0],):
        raise ValueError("Expected a 2-D CRC map with one frequency per row.")
    if not np.isfinite(freqs).all() or np.any(freqs <= 0):
        raise ValueError("freqs must contain finite positive values.")
    if band.shape != (2,) or not np.isfinite(band).all() or not 0 <= band[0] < band[1]:
        raise ValueError(
            "resp_freq_band must contain two finite increasing bounds in Hz."
        )
    if coi is not None and np.size(coi) != crc.shape[1]:
        raise ValueError("coi must have one value per time point in crc.")

    finite = np.isfinite(crc)
    energy_crc = mean_crc_by_frequency(crc)
    ridge_indices = np.full(crc.shape[1], np.nan)
    band_rows = np.flatnonzero((freqs >= band[0]) & (freqs <= band[1]))
    if band_rows.size and finite.any():
        threshold = 0.1 * np.max(crc, where=finite, initial=-np.inf)
        band_crc = np.where(finite[band_rows], crc[band_rows], -np.inf)
        peak_rows = band_crc.argmax(axis=0)
        peak_values = band_crc[peak_rows, np.arange(crc.shape[1])]
        keep = peak_values >= threshold
        ridge_indices[keep] = band_rows[peak_rows[keep]]

    return ridge_indices, energy_crc


def calculate_median_respfreq(
    crc: np.ndarray,
    freqs: np.ndarray,
    time_edr: np.ndarray,
    resp_freq: np.ndarray,
) -> np.ndarray:
    """Return the median CRC in the paced band around each minute's breathing target.

    Supply one target in Hz per minute, e.g. np.arange(6, 19, 2) / 60.
    time_edr is in seconds relative to protocol onset. Each output sample
    summarizes the finite in-band frequency bins in its own CRC column.
    Samples outside the schedule or without finite in-band CRC receive NaN.
    """
    crc = np.asarray(crc, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    time_edr = np.asarray(time_edr, dtype=float)
    resp_freq = np.asarray(resp_freq, dtype=float)
    if (
        freqs.ndim != 1
        or time_edr.ndim != 1
        or crc.shape != (freqs.size, time_edr.size)
    ):
        raise ValueError(
            "Expected one CRC row per frequency and one column per timestamp."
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

    median_crc = np.full(time_edr.shape, np.nan)
    for minute, target_hz in enumerate(resp_freq):
        columns = (time_edr >= 60 * minute) & (time_edr < 60 * (minute + 1))
        rows = (freqs >= target_hz - PACED_BAND_HALF_WIDTH_HZ) & (
            freqs <= target_hz + PACED_BAND_HALF_WIDTH_HZ
        )
        if columns.any() and rows.any():
            values = np.ma.masked_invalid(crc[np.ix_(rows, columns)])
            median_crc[columns] = np.ma.median(values, axis=0).filled(np.nan)
    return median_crc
