import numpy as np
import pycwt
import pytest

from crc_analysis.crc.wavelet import calculate_crc


def test_crc_fallback_matches_normalized_pycwt(monkeypatch):
    """Both XWT paths must agree even when RR and EDR have very different scales."""
    fs = 4
    time = np.arange(180 * fs) / fs
    rng = np.random.default_rng(42)
    rr = 900 + 40 * np.sin(2 * np.pi * 0.2 * time) + 12 * rng.normal(size=time.size)
    edr = (
        3 + 2 * np.sin(2 * np.pi * 0.2 * time + 0.4) + 0.5 * rng.normal(size=time.size)
    )

    standard = calculate_crc(rr, edr, time, fs)
    assert standard["xwt_method"] == "pycwt.xwt"
    assert standard["xwt_error"] is None

    # Check the absolute scale against PyCWT's original normalized transform.
    mother = pycwt.Morlet(6)
    reference, *_ = pycwt.xwt(
        rr,
        edr,
        dt=1 / fs,
        dj=1 / 12,
        s0=1 / (mother.flambda() * 0.6),
        J=standard["freqs"].size - 1,
        wavelet=mother,
        normalize=True,
    )
    np.testing.assert_allclose(standard["xwt"], reference, rtol=1e-12, atol=1e-12)

    def fail_significance(*args, **kwargs):
        raise Warning("AR(1) estimation failed")

    monkeypatch.setattr(pycwt, "xwt", fail_significance)
    fallback = calculate_crc(rr, edr, time, fs)
    assert fallback["xwt_method"] == "direct_cwt_fallback"
    assert "AR(1)" in fallback["xwt_error"]
    for key in ("xwt", "CRC", "wct", "phase", "freqs", "coi"):
        assert np.isfinite(standard[key]).all()
        np.testing.assert_allclose(fallback[key], standard[key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("constant_signal", ["rr_intervals", "edr"])
def test_crc_rejects_constant_signals(constant_signal):
    time = np.arange(120) / 4
    signals = {"rr_intervals": 900 + np.sin(time), "edr": np.cos(time)}
    signals[constant_signal] = np.full_like(time, 0.1)
    with pytest.raises(ValueError, match=constant_signal):
        calculate_crc(**signals, time_edr=time, fs=4)
