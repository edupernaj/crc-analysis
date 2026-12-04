import numpy as np
import pycwt as wavelet


def calculate_rsa(
    rr_intervals: np.ndarray,
    time_rr: np.ndarray,
    fs: float,
) -> dict:
    """Compute the complex Morlet CWT of uniformly resampled RR intervals.

    Supply RR intervals in milliseconds and aligned timestamps in seconds.
    The mean is removed before transformation, preserving interval variability
    in physical units. The frequency grid follows the CRC grid (12 voices
    per octave, approximately 0.02–0.6 Hz).

    Returns complex coefficients in CWT and local wavelet power in power
    (ms² under PyCWT's normalization), both shaped (frequency, time).
    freqs is in Hz, sj contains scales in seconds, and coi is the maximum
    reliable Fourier period in seconds per timestamp.
    """
    rr_intervals = np.asarray(rr_intervals, dtype=float)
    time_rr = np.asarray(time_rr, dtype=float)

    # PyCWT cannot interpret short, misaligned, or missing-value inputs safely.
    if rr_intervals.ndim != 1 or time_rr.ndim != 1:
        raise ValueError("RR intervals and timestamps must be one-dimensional.")
    if len(rr_intervals) < 2 or len(time_rr) < 2:
        raise ValueError("Not enough valid data points for wavelet analysis.")
    if len(rr_intervals) != len(time_rr):
        raise ValueError("rr_intervals and time_rr must have the same length.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be positive.")
    if not np.isfinite(rr_intervals).all():
        raise ValueError("rr_intervals must contain only finite values.")
    if not np.isfinite(time_rr).all() or np.any(np.diff(time_rr) <= 0):
        raise ValueError("time_rr must be finite and strictly increasing.")
    if not np.allclose(np.diff(time_rr), 1.0 / fs, rtol=1e-3, atol=1e-6):
        raise ValueError("time_rr must be uniformly sampled at the supplied fs.")

    # Fixed Morlet and frequency-grid parameters used by the CRC definition.
    mother = wavelet.Morlet(6)
    dt = 1 / fs  # Time step based on the sampling frequency

    # Frequency limits for the wavelet transform
    f_min = 0.02  # Minimum frequency in Hz
    f_max = 0.6  # Maximum frequency in Hz

    if fs / 2 <= f_max:
        raise ValueError(f"The sampling Nyquist frequency must exceed {f_max} Hz.")

    dj = 1 / 12  # Scale resolution
    S0 = 1 / (mother.flambda() * f_max)
    J = int(np.ceil(np.log2(f_max / f_min) / dj))

    cwt, sj, freqs, coi, _, _ = wavelet.cwt(
        signal=rr_intervals - rr_intervals.mean(),
        dt=dt,
        dj=dj,
        s0=S0,
        J=J,
        wavelet=mother,
    )

    return {
        "CWT": cwt,
        "power": np.abs(cwt) ** 2,
        "freqs": freqs,
        "coi": coi,
        "sj": sj,
    }
