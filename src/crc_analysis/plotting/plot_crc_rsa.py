"""Compare CRC and respiratory HRV for paced-breathing recordings."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np


def plot_crc_rsa(results_crc: dict, results_rsa: dict, *, title: str = "") -> Figure:
    """Plot both assessment maps and their respiratory-band medians on aligned time axes.

    Pass the dictionaries returned by crc_assessment and rsa_assessment for the
    same recording and pacing frequency. Each column retains its metric's units
    and color scale. Dashed lines delimit the band summarized in the trace below.
    Shading marks the cone-of-influence edge region. The returned figure can be
    saved or displayed by the caller.
    """
    time = np.asarray(results_crc["time_edr"])
    band = results_crc["crc_details"]["hf_band"]
    if not np.array_equal(time, results_rsa["time_vector"]):
        raise ValueError("CRC and RSA must refer to the same time samples.")
    if not np.allclose(band, results_rsa["rsa_details"]["hf_band"]):
        raise ValueError("CRC and RSA must summarize the same respiratory band.")

    panels = (
        ("CRC", results_crc["crc_results"], "CRC", results_crc["avg_crc_hf"]),
        (
            "RR wavelet power (ms²)",
            results_rsa["rsa_results"],
            "power",
            results_rsa["median_rsa_hf"],
        ),
    )
    for label, _, _, median in panels:
        if np.shape(median) != time.shape:
            raise ValueError(
                f"{label} needs a respiratory-band median for each timestamp."
            )

    fig, axes = plt.subplots(
        2, 2, sharex=True, figsize=(13, 6), height_ratios=(2, 1), layout="constrained"
    )
    axes[0, 1].sharey(axes[0, 0])
    fig.suptitle(title or "CRC and respiratory HRV during paced breathing")
    for column, (label, wavelet, key, median) in enumerate(panels):
        map_ax, trace_ax = axes[:, column]
        freq = wavelet["freqs"]
        mesh = map_ax.pcolormesh(
            time, freq, wavelet[key], shading="auto", cmap="viridis"
        )
        fig.colorbar(mesh, ax=[map_ax, trace_ax], label=label, shrink=0.75)
        # The COI is a period in seconds. Frequencies below its reciprocal
        # are edge-affected. Clip the shading to the measured frequency grid.
        period = np.asarray(wavelet["coi"])
        boundary = np.divide(
            1.0, period, out=np.full(period.shape, np.inf), where=period > 0
        )
        map_ax.fill_between(
            time,
            np.min(freq),
            np.clip(boundary, np.min(freq), np.max(freq)),
            color="white",
            alpha=0.3,
        )
        for limit in band:
            map_ax.axhline(limit, color="white", linestyle="--", linewidth=1)
        map_ax.set_title(label)
        # Plot the assessment output directly so COI-masked samples stay gaps.
        trace_ax.plot(time, median, linewidth=1)
        trace_ax.set(
            xlabel="Time (s)",
            ylabel=label,
            title=f"Median across {band[0]:g}–{band[1]:g} Hz",
        )
    axes[0, 0].set_ylabel("Frequency (Hz)")
    axes[0, 0].set_xlim(time[0], time[-1])
    return fig


def plot_crc_rsa_risrsa25(
    results_crc: dict, results_rsa: dict, *, title: str = ""
) -> Figure:
    """Compare RIS RSA 25 maps and medians from the same incremental recording.

    Dashed segments bound the frequency bins used for each minute's median.
    Each map uses its own assessment bandwidth. Shading marks the wavelet
    cone of influence, and dotted lines mark target changes on the traces.
    """
    time = np.asarray(results_crc["time_edr"])
    if not np.array_equal(time, results_rsa["time_vector"]):
        raise ValueError("CRC and RSA must refer to the same time samples.")
    targets = np.asarray(results_crc["resp_freqs_band"])
    if not np.array_equal(targets, results_rsa["resp_freqs_band"]):
        raise ValueError("CRC and RSA must use the same paced breathing schedule.")
    widths = (
        results_crc["paced_band_half_width_hz"],
        results_rsa["paced_band_half_width_hz"],
    )
    panels = (
        ("CRC", results_crc["crc_results"], "CRC", results_crc["median_crc_resp"]),
        (
            "RR wavelet power (ms²)",
            results_rsa["rsa_results"],
            "power",
            results_rsa["median_rsa_resp"],
        ),
    )
    for label, _, _, median in panels:
        if np.shape(median) != time.shape:
            raise ValueError(
                f"{label} needs a respiratory-band median for each timestamp."
            )

    fig, axes = plt.subplots(
        2, 2, sharex=True, figsize=(13, 6), height_ratios=(2, 1), layout="constrained"
    )
    axes[0, 1].sharey(axes[0, 0])
    fig.suptitle(title or "CRC and respiratory HRV during paced breathing")
    for column, (label, wavelet, key, median) in enumerate(panels):
        map_ax, trace_ax = axes[:, column]
        freq = wavelet["freqs"]
        mesh = map_ax.pcolormesh(
            time, freq, wavelet[key], shading="auto", cmap="viridis"
        )
        fig.colorbar(mesh, ax=[map_ax, trace_ax], label=label, shrink=0.75)
        # The COI is a period in seconds. Frequencies below its reciprocal
        # are edge-affected. Clip the shading to the measured frequency grid.
        period = np.asarray(wavelet["coi"])
        boundary = np.divide(
            1.0, period, out=np.full(period.shape, np.inf), where=period > 0
        )
        map_ax.fill_between(
            time,
            np.min(freq),
            np.clip(boundary, np.min(freq), np.max(freq)),
            color="white",
            alpha=0.3,
        )
        half_width = widths[column]
        # Match the assessment windows [60*m, 60*(m+1)), measured from
        # protocol zero even when the first usable RR sample is later.
        for minute, target in enumerate(targets):
            start = max(time[0], 60 * minute)
            stop = min(time[-1], 60 * (minute + 1))
            if start >= stop:
                continue
            map_ax.hlines(
                [target - half_width, target + half_width],
                start,
                stop,
                colors="white",
                linestyles="--",
                linewidth=1,
            )
            if minute and start == 60 * minute:
                trace_ax.axvline(start, color="0.6", linestyle=":", linewidth=0.8)
                map_ax.axvline(start, color="1", linestyle=":", linewidth=0.8)
        map_ax.set_title(label)
        # Retain gaps outside the scheduled minutes.
        trace_ax.plot(time, median, linewidth=1)
        trace_ax.set(
            xlabel="Time (s)",
            ylabel=label,
            title=f"Median within ±{half_width:g} Hz of paced rate",
        )
    axes[0, 0].set_ylabel("Frequency (Hz)")
    axes[0, 0].set_xlim(time[0], time[-1])
    return fig
