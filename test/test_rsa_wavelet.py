import numpy as np

from crc_analysis.rsa.wavelet import (
    calculate_median_incremental_respfreq,
    calculate_median_rsa,
    calculate_ridge_rsa,
    calculate_rsa,
)


def test_morlet_power_and_respiratory_summaries():
    time = np.arange(4 * 180) / 4
    modulation = 40 * np.sin(2 * np.pi * 0.2 * time)
    result = calculate_rsa(900 + modulation, time, 4)
    wave, power, freqs = result["CWT"], result["power"], result["freqs"]
    interior = (time >= 30) & (time < 150)

    np.testing.assert_allclose(power, wave.real**2 + wave.imag**2)
    np.testing.assert_allclose(
        calculate_rsa(900 + 2 * modulation, time, 4)["power"], 4 * power, atol=1e-9
    )
    peak_hz = freqs[power[:, interior].mean(axis=1).argmax()]
    assert abs(peak_hz - 0.2) < 0.01

    rows = (freqs >= 0.15) & (freqs <= 0.25)
    for data in (wave, power):
        _, trace, _ = calculate_median_rsa(
            data, freqs=freqs, resp_freq=0.2, coi=result["coi"]
        )
        assert np.isnan(trace[0])
        np.testing.assert_allclose(
            trace[interior], np.median(power[rows][:, interior], axis=0)
        )
        ridge, _ = calculate_ridge_rsa(data, freqs, None, (0.05, 0.6))
        assert np.isfinite(ridge[interior]).all()
        paced = calculate_median_incremental_respfreq(data, freqs, time, [0.1, 0.2])
        stage = (time >= 60) & (time < 120)
        band = (freqs >= 0.17) & (freqs <= 0.23)
        np.testing.assert_allclose(
            paced[stage], np.median(power[band][:, stage], axis=0)
        )
        assert np.isnan(paced[time >= 120]).all()
