import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from scipy.ndimage import gaussian_filter1d

from crc_analysis.crc.wavelet.average import (
    PACED_BAND_HALF_WIDTH_HZ,
    mean_crc_by_frequency,
)


def plot_crc_spectrum(crc_result: dict, time_s: np.ndarray) -> Figure:
    """Plot a calculate_crc result and its time-mean CRC on a shared frequency axis.

    Pass the same timestamps in seconds as supplied to calculate_crc. Shading
    marks edge-affected values below the cone-of-influence boundary. The profile
    includes all finite timestamps, matching the pipeline's energy_crc.
    """
    crc = np.asarray(crc_result["CRC"], dtype=float)
    freqs = np.asarray(crc_result["freqs"], dtype=float)
    coi = np.asarray(crc_result["coi"], dtype=float)
    time_s = np.asarray(time_s, dtype=float)
    if freqs.ndim != 1 or time_s.ndim != 1 or crc.shape != (freqs.size, time_s.size):
        raise ValueError(
            "Expected one CRC row per frequency and one column per timestamp."
        )
    if coi.shape != time_s.shape:
        raise ValueError("Expected one cone-of-influence period per timestamp.")

    fig, (map_ax, profile_ax) = plt.subplots(
        1, 2, sharey=True, width_ratios=(4, 1), figsize=(10, 4), layout="constrained"
    )
    mesh = map_ax.pcolormesh(time_s, freqs, crc, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=map_ax, label="CRC")
    lower, upper = freqs.min(), freqs.max()
    boundary_hz = np.divide(1.0, coi, out=np.full_like(coi, np.inf), where=coi > 0)
    map_ax.fill_between(
        time_s, lower, np.clip(boundary_hz, lower, upper), color="white", alpha=0.25
    )
    map_ax.plot(time_s, boundary_hz, color="white", linestyle="--", linewidth=1)
    map_ax.set(
        title="Cardiorespiratory coupling",
        xlabel="Time [s]",
        ylabel="Frequency [Hz]",
        ylim=(lower, upper),
    )
    profile_ax.plot(mean_crc_by_frequency(crc), freqs)
    profile_ax.set(title="Frequency profile", xlabel="Time-mean CRC")
    return fig


def plot_crc(
    CRC,
    time_edr,
    freqs,
    coi,
    HF,
    energy_crc,
    avg_CRC_HF,
    session_name,
    *,
    metric_label="CRC",
    map_title="Cardiorespiratory coupling through wavelet analysis",
) -> Figure:
    """Plot the CRC map, cone of influence, spectrum, and HF summary trace.

    Parameters
    ----------
    CRC : np.ndarray
        2D array of CRC values.
    time_edr : np.ndarray
        Time vector corresponding to the CRC values.
    freqs : np.ndarray
        Array of frequencies corresponding to the CRC values.
    coi : np.ndarray
        Cone-of-influence periods in seconds for the wavelet transform.
    HF : tuple
        Selected respiratory HF band in Hz.
    energy_crc : np.ndarray
        Array of energy CRC values for each frequency.
    avg_CRC_HF : np.ndarray
        Median CRC trace within the selected HF band; edge-invalid values may be NaN.
    session_name : str
        Session identifier for the plot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure object containing the CRC analysis plots.

    """
    plt.rcParams.update(
        {
            # Figure defaults.
            "figure.figsize": (12, 4),
            "figure.dpi": 200,
            "figure.facecolor": "white",
            # Font sizes.
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.titlesize": 14,
            # Axes appearance.
            "axes.linewidth": 0.8,
            "axes.edgecolor": "0.2",
            "axes.facecolor": "white",
            # Grid appearance.
            "axes.grid": True,
            "grid.linestyle": (0, (1, 5)),
            "grid.color": "0.65",
            "grid.linewidth": 0.6,
            # Tick direction and sizes.
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            # Line defaults.
            "lines.linewidth": 0.7,
            "lines.color": "0.2",
            # Figure-saving defaults.
            "savefig.bbox": "tight",
        }
    )
    mapPos = np.array([0.08, 0.35, 0.7, 0.6])
    yPos = np.array([0.81, 0.35, 0.14, 0.6])
    xPos = np.array([0.145, 0.08, 0.635, 0.2])
    times_change = np.arange(60, 481, 60)

    figprops = dict(figsize=(15, 10), dpi=72)
    fig = plt.figure(**figprops)
    levels = np.linspace(CRC.min(), CRC.max(), 100)

    # Main panel: time-frequency CRC strength.
    ax = plt.axes(mapPos)
    pcm = ax.contourf(time_edr, freqs, CRC, levels=levels, cmap="viridis")
    fig.colorbar(
        pcm,
        ax=ax,
        label=metric_label,
        location="left",
        fraction=0.03,
        pad=0.065,
        panchor=False,
    )

    # The cone of influence marks where edge effects become important.
    coi_freq = 1 / coi
    ax.plot(time_edr, coi_freq, "w--", linewidth=2)

    ax.axhline(HF[0], color="white", linestyle="--", label="Narrow HF band")
    ax.axhline(HF[1], color="white", linestyle="--", label="Narrow HF band")
    ax.annotate(
        "Narrow HF band",
        xy=(time_edr[-1] - 60, HF[1] - 0.015),
        xytext=(time_edr[-1] - 60, HF[1] - 0.015),
        color="white",
    )

    # Hatch the unreliable edge region so it is not over-interpreted.
    ax.fill_between(time_edr, 0, coi_freq, color="white", alpha=0.3, hatch="x")

    for i in times_change:
        ax.axvline(i, color="white", linestyle="--")
        if (i / 60) % 2 == 1:
            ax.annotate(
                "no pain", xy=(i - 8, freqs.max() - 0.055), rotation=90, color="white"
            )
        else:
            ax.annotate(
                "pain", xy=(i - 8, freqs.max() - 0.03), rotation=90, color="white"
            )
    ax.set(
        title=f"a) {map_title} - Session {session_name}",
        ylabel="Frequency [Hz]",
        ylim=(min(freqs), max(freqs)),
        xlim=(min(time_edr), max(time_edr)),
    )
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.xaxis.set_major_locator(plt.MultipleLocator(50))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(10))

    # Secondary panel: frequency-wise mean CRC energy.
    bx = plt.axes(yPos, sharey=ax)
    bx.plot(energy_crc, freqs, label=f"Time-mean {metric_label}")
    bx.axhline(HF[0], color="black", linestyle="--", label="Narrow HF band")
    bx.axhline(HF[1], color="black", linestyle="--")
    bx.annotate(
        "Narrow HF band",
        xy=(energy_crc.max() - 25, HF[1] - 0.015),
        xytext=(energy_crc.max() - 25, HF[1] - 0.015),
        color="black",
    )
    bx.set(title="b) Mean across time by frequency", xlabel=f"Mean {metric_label}")

    # Final panel: CRC trace in the selected respiratory band.
    cx = plt.axes(xPos, sharex=ax)
    cx.plot(
        time_edr,
        avg_CRC_HF,
        label=f"Median {metric_label} in narrow HF band",
        color="red",
    )
    for i in times_change:
        cx.axvline(i, color="black", linestyle="--")
        if (i / 60) % 2 == 1:
            cx.annotate(
                "no pain",
                xy=(i - 8, avg_CRC_HF.max() * 0.81),
                rotation=90,
                color="black",
            )
        else:
            cx.annotate(
                "pain", xy=(i - 8, avg_CRC_HF.max() * 0.9), rotation=90, color="black"
            )
    cx.set(
        title=f"c) Median {metric_label} in narrow HF band",
        xlabel="Time [s]",
        ylabel=f"Median {metric_label}",
    )
    return fig


def plot_crc_risrsa25(
    CRC,
    time_edr,
    freqs,
    resp_band,
    coi,
    ridge,
    energy_crc,
    session_name,
    *,
    median_crc_resp,
    resp_freqs_band,
    paced_half_width_hz=PACED_BAND_HALF_WIDTH_HZ,
    metric_label="CRC",
    map_title="Cardiorespiratory coupling through wavelet analysis",
) -> Figure:
    """Plot the CRC map, cone of influence spectrum, and paced-breathing median CRC.

    Parameters
    ----------
    CRC : np.ndarray
        2D array of CRC values.
    time_edr : np.ndarray
        Time vector corresponding to the CRC values.
    freqs : np.ndarray
        Array of frequencies corresponding to the CRC values.
    coi : np.ndarray
        Cone-of-influence periods in seconds for the wavelet transform.
    resp_band : tuple
        Respiratory ridge search band in Hz.
    energy_crc : np.ndarray
        Array of energy CRC values for each frequency.
    median_crc_resp : np.ndarray
        Median CRC per timestamp within the paced frequency band.
    resp_freqs_band : sequence of float
        Paced breathing targets in Hz, one per minute from protocol onset.
    ridge : np.ndarray
        Full frequency-row indices, with NaN at rejected time points.
    session_name : str
        Session identifier for the plot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure object containing the CRC analysis plots.

    """
    plt.rcParams.update(
        {
            # Figure defaults.
            "figure.figsize": (12, 4),
            "figure.dpi": 200,
            "figure.facecolor": "white",
            # Font sizes.
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.titlesize": 14,
            # Axes appearance.
            "axes.linewidth": 0.8,
            "axes.edgecolor": "0.2",
            "axes.facecolor": "white",
            # Grid appearance.
            "axes.grid": True,
            "grid.linestyle": (0, (1, 5)),
            "grid.color": "0.65",
            "grid.linewidth": 0.6,
            # Tick direction and sizes.
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            # Line defaults.
            "lines.linewidth": 0.7,
            "lines.color": "0.2",
            # Figure-saving defaults.
            "savefig.bbox": "tight",
        }
    )
    mapPos = np.array([0.08, 0.38, 0.7, 0.56])
    yPos = np.array([0.81, 0.38, 0.14, 0.56])
    times_change = np.arange(60, 481, 60)

    figprops = dict(figsize=(15, 10), dpi=72)
    fig = plt.figure(**figprops)
    levels = 100

    # Main panel: time-frequency CRC strength.
    ax = plt.axes(mapPos)
    pcm = ax.contourf(time_edr, freqs, CRC, levels=levels, cmap="viridis")
    fig.colorbar(
        pcm,
        ax=ax,
        label="CRC",
        location="left",
        fraction=0.03,
        pad=0.065,
        panchor=False,
    )

    # The cone of influence marks where edge effects become important.
    coi_freq = 1 / coi
    ax.plot(time_edr, coi_freq, "w--", linewidth=2)

    # Smooth each uninterrupted run independently so gaps stay empty.
    ridge = np.asarray(ridge, dtype=float)
    valid = np.isfinite(ridge)
    ridge_hz = np.full(ridge.shape, np.nan)
    starts, stops = (
        np.flatnonzero(np.diff(valid, prepend=False, append=False)).reshape(-1, 2).T
    )
    for start, stop in zip(starts, stops):
        rows = ridge[start:stop].astype(int)
        ridge_hz[start:stop] = gaussian_filter1d(
            np.asarray(freqs, dtype=float)[rows], sigma=7
        )
    ax.plot(time_edr, ridge_hz, "g.-", markersize=2, linewidth=2, label="CRC ridge")

    ax.axhline(
        resp_band[0],
        color="white",
        linestyle="--",
        label="Respiratory frequencies band",
    )
    ax.axhline(
        resp_band[1],
        color="white",
        linestyle="--",
        label="Respiratory frequencies band",
    )
    ax.annotate(
        "Respiratory frequency band",
        xy=(time_edr[-1] - 60, resp_band[1] - 0.015),
        xytext=(time_edr[-1] - 60, resp_band[1] - 0.015),
        color="white",
    )

    # Hatch the unreliable edge region so it is not over-interpreted.
    ax.fill_between(time_edr, 0, coi_freq, color="white", alpha=0.3, hatch="x")

    for i in times_change:
        ax.axvline(i, color="white", linestyle="--")
        if (i / 60) % 2 == 1:
            ax.annotate(
                "no pain", xy=(i - 8, freqs.max() - 0.055), rotation=90, color="white"
            )
        else:
            ax.annotate(
                "pain", xy=(i - 8, freqs.max() - 0.03), rotation=90, color="white"
            )
    ax.set(
        title=f"a) {map_title} - Session {session_name}",
        ylabel="Frequency [Hz]",
        ylim=(min(freqs), max(freqs)),
        xlim=(min(time_edr), max(time_edr)),
    )
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.xaxis.set_major_locator(plt.MultipleLocator(50))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(10))

    # Secondary panel: frequency-wise mean CRC energy.
    bx = plt.axes(yPos, sharey=ax)
    bx.plot(energy_crc, freqs, label="Energy of CRC")
    bx.axhline(resp_band[0], color="black", linestyle="--", label="Narrow HF band")
    bx.axhline(resp_band[1], color="black", linestyle="--")
    bx.annotate(
        "Narrow HF band",
        xy=(energy_crc.max() - 25, resp_band[1] - 0.015),
        xytext=(energy_crc.max() - 25, resp_band[1] - 0.015),
        color="black",
    )
    bx.set(title=f"b) Median {metric_label} across frequencies", xlabel="Median CRC")

    # Align the median trace with the map after the colorbar has taken its space.
    map_bounds = ax.get_position()
    cx = fig.add_axes([map_bounds.x0, 0.08, map_bounds.width, 0.22], sharex=ax)
    cx.plot(time_edr, median_crc_resp, color="firebrick", label="Median CRC")
    cx.set(
        title=f"c) Median {metric_label} within ±{paced_half_width_hz:g} Hz of the paced breathing rate",
        xlabel="Time [s]",
        ylabel="Median CRC",
    )
    xmin, xmax = ax.get_xlim()
    for minute, target_hz in enumerate(resp_freqs_band):
        start = 60 * minute
        stop = start + 60
        if xmin < stop < xmax:
            cx.axvline(stop, color="0.4", linestyle="--")
        left, right = max(start, xmin), min(stop, xmax)
        if left < right:
            ax.hlines(
                [
                    target_hz - paced_half_width_hz,
                    target_hz + paced_half_width_hz,
                ],
                left,
                right,
                colors="cyan",
                linestyles="--",
                linewidth=1.5,
                label="Paced breathing band",
            )
            cx.text(
                (left + right) / 2,
                0.96,
                f"{target_hz * 60:g} br/min",
                transform=cx.get_xaxis_transform(),
                ha="center",
                va="top",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1),
            )
    return fig
