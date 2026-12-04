"""
Generate block-level CRC results for t0, t1 conditions (both timestamps),
to be used for the statistical analysis report.

Experimental design
-------------------
both t0, t1 conditions are analysed.

The selected incremental paced breathing sequence is used in every condition session:

    segment 1 -> 6 br/min
    segment 2 -> 8 br/min
    segment 3 -> 10 br/min
    segment 4 -> 12 br/min
    segment 5 -> 14 br/min
    segment 6 -> 16 br/min
    segment 7 -> 18 br/min


The output contains one row per participant x segment x condition. Five
seconds at both ends of each 60-second segment are excluded to reduce contamination
from condition transitions and wavelet edge effects.

Quality control
--------------
Non-finite CRC/WCT samples, poor beat detection, unusable ECG leads, and incomplete
segments are not silently converted into model observations. Segment-level quality
metrics are written to the output table, while participant/session-level failures and
incomplete segment sets are written to ``output_RISRSA25/results/processing_failures.csv``.

Primary outcome
---------------
``crc_log_power`` is the natural-log transformed block-level CRC median.

The raw CRC median is retained as ``crc_median`` for transparency, but the
statistical analysis should use ``crc_log_power``.

The log transformation is appropriate because CRC is an energy-like positive
quantity and the transformation makes multiplicative differences easier to
model and interpret. Because the power is strictly positive, the natural
logarithm is used directly; no offset is added.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import crc_analysis.crc.wavelet as crc_wavelet
from crc_analysis.crc.wavelet.average import PACED_BAND_HALF_WIDTH_HZ
from crc_analysis.input import DataLoaderEcg12
from crc_analysis.pipelines_risrsa25 import crc_assessment_risrsa25

DATA_ROOT = Path("data")
EXPERIMENT_NAME = "RIS RSA 25"
EXPECTED_CONDITIONS = [
    "t0",
    "t1",
]

SEGMENT_DURATION = 60.0  # nominal experimental segment duration in seconds
TRANSITION_BUFFER_SECONDS = 5.0  # discard each transition-adjacent edge in seconds
MIN_VALID_FRACTION = 0.80  # minimum finite CRC/WCT fraction inside the analysis window
RESP_FREQS_HZ = [bpm / 60 for bpm in range(6, 19, 2)]
N_RETAINED_SEGMENTS = len(RESP_FREQS_HZ)
TOTAL_SEGMENTS = N_RETAINED_SEGMENTS + 1

FS_NEW = 4  # we resample the signal to a lower rate for downstream analysis.
RESP_BAND = (0.05, 0.6)
RESULTS_FOLDER = Path("output_RISRSA25/results")


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------
def _safe_nanpower(values: np.ndarray) -> float:
    """Return the median of finite values or NaN if none exist."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(np.power(np.abs(values), 2))) if values.size else float("nan")


def _safe_nanmean(values: np.ndarray) -> float:
    """Return the mean of finite values or NaN if none exist."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def _safe_nanstd(values: np.ndarray) -> float:
    """Return the sample SD of finite values or NaN if fewer than two exist."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if values.size > 1 else float("nan")


def _log_crc(value: float) -> float:
    """
    Log-transform a CRC value.

    CRC must be strictly positive for the natural logarithm. We deliberately
    do not add an arbitrary constant to the data because that would change
    the scientific meaning of the outcome.
    """
    if not np.isfinite(value):
        return float("nan")
    if value <= 0:
        raise ValueError(f"CRC median must be > 0 for log transformation; got {value}.")
    return float(np.log(value))


# ---------------------------------------------------------------------------
# Segment summarisation
# ---------------------------------------------------------------------------
def summarize_segment(
    result: dict,
    segment_number: int,
    segment_duration_s: float,
    minimum_valid_fraction: float,
    transition_buffer_s: float = 0.0,
) -> dict | None:
    """
    Summarise one paced breathing frequency segment after transition and quality filtering.

    Segment numbering is one-based. Only segments 1-7 are retained.
    Segment 8 is intentionally excluded.

    Each segment is paired to an experimentally designed paced breathing frequency,
    ranging from 6 to 18 with 2 br/min intervals

    Parameters
    ----------
    result
        Pipeline result containing the aligned time, CRC, WCT, and feature diagnostics.
    segment_number
        One-based protocol segment number; segment 8 is excluded by design.
    segment_duration_s
        Nominal duration of a protocol segment.
    minimum_valid_fraction
        Minimum finite CRC/WCT proportion retained inside the analysis window.
    transition_buffer_s
        Seconds removed from both ends of the nominal segment.

    Returns
    -------
    dict or None
        Block summary and quality metrics, or ``None`` when the segment fails quality checks.
    """
    if not 1 <= segment_number <= TOTAL_SEGMENTS:
        raise ValueError(f"Invalid segment number: {segment_number}.")

    if segment_number > N_RETAINED_SEGMENTS:
        return None

    if segment_duration_s <= 0:
        raise ValueError("segment_duration_s must be positive.")
    if transition_buffer_s < 0 or 2 * transition_buffer_s >= segment_duration_s:
        raise ValueError(
            "transition_buffer_s must be non-negative and leave data inside the segment."
        )

    if not 0 < minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be between 0 and 1.")

    time = np.asarray(result["time_edr"], dtype=float)
    crc = np.asarray(result["median_crc_resp"], dtype=float)
    wct = np.asarray(result["median_wct_resp"], dtype=float)
    if time.ndim != 1 or crc.shape != time.shape or wct.shape != time.shape:
        raise ValueError("Paced CRC and WCT must each have one value per timestamp.")
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("time_edr must be finite and strictly increasing.")

    target_hz = RESP_FREQS_HZ[segment_number - 1]
    segment_start = (segment_number - 1) * segment_duration_s
    segment_end = segment_start + segment_duration_s
    analysis_start = segment_start + transition_buffer_s
    analysis_end = segment_end - transition_buffer_s
    mask = (time >= analysis_start) & (time < analysis_end)
    expected_samples = round((analysis_end - analysis_start) * FS_NEW)
    if np.count_nonzero(mask) != expected_samples or not expected_samples:
        return None

    crc_segment = crc[mask]
    wct_segment = wct[mask]
    valid_crc = np.isfinite(crc_segment)
    valid_wct = np.isfinite(wct_segment)
    valid_fraction = float(np.mean(valid_crc))
    wct_valid_fraction = float(np.mean(valid_wct))
    if min(valid_fraction, wct_valid_fraction) < minimum_valid_fraction:
        return None
    crc_power = _safe_nanpower(crc_segment)
    if crc_power <= 0:
        return None

    # Report full paced-band COI coverage alongside the pipeline's band median.
    coi = np.asarray(result["crc_results"]["coi"])[mask]
    coi_valid = np.isfinite(coi) & (coi >= 1 / (target_hz - PACED_BAND_HALF_WIDTH_HZ))

    return {
        "segment": segment_number,
        "paced_resp_bpm": round(target_hz * 60),
        "paced_resp_hz": target_hz,
        "block_start_s": segment_start,
        "block_end_s": segment_end,
        "analysis_start_s": analysis_start,
        "analysis_end_s": analysis_end,
        "transition_buffer_s": transition_buffer_s,
        "crc_power": crc_power,
        "crc_log_power": _log_crc(crc_power),
        "crc_mean": _safe_nanmean(crc_segment),
        "crc_sd": _safe_nanstd(crc_segment),
        "wct_median": _safe_nanpower(wct_segment),
        "wct_mean": _safe_nanmean(wct_segment),
        "n_timepoints": int(np.count_nonzero(mask)),
        "n_valid_crc": int(np.count_nonzero(valid_crc)),
        "valid_fraction": valid_fraction,
        "wct_valid_fraction": wct_valid_fraction,
        "rr_valid_fraction": float(
            result.get("feature_details", {}).get("rr_valid_fraction", np.nan)
        ),
        "n_usable_leads": int(
            result.get("feature_details", {}).get("n_usable_leads", 0)
        ),
        "coi_valid_fraction": float(np.mean(coi_valid)),
    }


# ---------------------------------------------------------------------------
# Session processing
# ---------------------------------------------------------------------------
def analyze_session(
    experiment_name: str,
    data_root: Path,
    session_name: str,
    condition_name: str,
    segment_duration_s: float,
    resp_band: tuple[float, float],
    minimum_valid_fraction: float,
    transition_buffer_s: float = 0.0,
) -> list[dict]:
    """
    Run the CRC pipeline for one participant/session(t0,t1).

    The cohort caller analyzes both visits. The first seven 60-s segments are
    interpreted as different incremental paced breathing frequencies.
    Segment eight is excluded.

    Used the new crc pipeline for experiment RIS RSA25

    Parameters
    ----------
    experiment_name
        Name of the experiment directory.
    data_root
        Root directory containing the experiment.
    session_name
        Participant/session identifier.
    condition_name
        Visit identifier (t0 or t1).
    segment_duration_s
        Experimental segment duration in seconds.
    resp_band
        Respiration band passed to the EDR extraction.
    minimum_valid_fraction
        Minimum fraction of finite CRC values required per block.
    transition_buffer_s
        Seconds removed from both ends of each segment before summarization.

    Returns
    -------
    list of dict
        One dictionary per valid experimental block.
    """
    if segment_duration_s != SEGMENT_DURATION:
        raise ValueError("The RIS RSA25 pipeline uses 60-second pacing stages.")
    result = crc_assessment_risrsa25(
        data_root=data_root,
        experiment_name=experiment_name,
        session_name=session_name,
        condition_name=condition_name,
        fs_new=FS_NEW,
        resp_band=resp_band,
        resp_freqs_band=RESP_FREQS_HZ,
        do_plot=False,
    )

    wavelet = result["crc_results"]
    result["median_wct_resp"] = crc_wavelet.calculate_median_respfreq(
        crc=wavelet["wct"],
        freqs=wavelet["freqs"],
        time_edr=result["time_edr"],
        resp_freq=RESP_FREQS_HZ,
    )

    rows: list[dict] = []

    for segment_number in range(1, N_RETAINED_SEGMENTS + 1):
        row = summarize_segment(
            result=result,
            segment_number=segment_number,
            segment_duration_s=segment_duration_s,
            minimum_valid_fraction=minimum_valid_fraction,
            transition_buffer_s=transition_buffer_s,
        )

        if row is None:
            continue

        row.update(
            {
                "participant": str(session_name),
                "session": condition_name,
                "experiment": experiment_name,
                "condition": condition_name,
                "resp_rate_bpm": float(result.get("resp_rate_bpm", np.nan)),
            }
        )

        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Complete cohort
# ---------------------------------------------------------------------------
def generate_dataset(
    data_root: Path,
    experiment_name: str,
    output_path: Path,
    segment_duration_s: float,
    resp_band: tuple[float, float],
    minimum_valid_fraction: float,
    transition_buffer_s: float = 0.0,
) -> pd.DataFrame:
    """
    Process all sessions and save the block-level paced-breathing CRC dataset.

    The resulting block-level dataset has at most:

        participants x 7 incremental paced breathing frequencies x 2 sessions

    observations.

    Parameters
    ----------
    data_root
        Root data directory.
    experiment_name
        Experiment directory name.
    output_path
        CSV file to create.
    segment_duration_s
        Duration of one experimental segment.
    resp_band
        Respiration frequency band.
    minimum_valid_fraction
    Minimum finite CRC/WCT fraction per segment.
    transition_buffer_s
        Seconds removed from both ends of each segment before summarization.

    Returns
    -------
    pandas.DataFrame
        Block-level analysis dataset with one row per participant, block, and condition.
    """
    experiment = DataLoaderEcg12(
        experiment_name=experiment_name,
        data_root=data_root,
    )

    all_rows: list[dict] = []
    failures: list[dict] = []

    for session_name in experiment.sessions:
        for condition_name in EXPECTED_CONDITIONS:
            if condition_name not in experiment[session_name].conditions:
                print(
                    f"Skipping {session_name}: condition '{condition_name}' not found."
                )
                failures.append(
                    {
                        "participant": str(session_name),
                        "condition": condition_name,
                        "error_type": "MissingCondition",
                        "error": "Condition not found",
                    }
                )
                continue

            print(f"Processing participant/session: {session_name}")

            try:
                rows = analyze_session(
                    experiment_name=experiment_name,
                    data_root=data_root,
                    session_name=session_name,
                    condition_name=condition_name,
                    segment_duration_s=segment_duration_s,
                    resp_band=resp_band,
                    minimum_valid_fraction=minimum_valid_fraction,
                    transition_buffer_s=transition_buffer_s,
                )

                all_rows.extend(rows)
                print(f"  retained {len(rows)} condition segments")
                if len(rows) != N_RETAINED_SEGMENTS:
                    retained_segments = {int(row["segment"]) for row in rows}
                    missing_segments = sorted(
                        set(range(1, N_RETAINED_SEGMENTS + 1)) - retained_segments
                    )
                    failures.append(
                        {
                            "participant": str(session_name),
                            "condition": condition_name,
                            "error_type": "IncompleteSegments",
                            "error": (
                                f"Retained {len(rows)}/{N_RETAINED_SEGMENTS} segments; "
                                f"missing segments {missing_segments}"
                            ),
                        }
                    )

            except Exception as exc:
                # Keep the rest of the cohort running, but record the failure for auditability.
                print(f"  ERROR: {type(exc).__name__}: {exc}")
                failures.append(
                    {
                        "participant": str(session_name),
                        "condition": condition_name,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

    df = pd.DataFrame(all_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    failure_path = output_path.parent / "processing_failures.csv"
    pd.DataFrame(
        failures, columns=["participant", "condition", "error_type", "error"]
    ).to_csv(failure_path, index=False)
    print(f"Processing failures/skips: {len(failures)}")
    print(f"Failure log: {failure_path}")

    if df.empty:
        raise RuntimeError("No valid paced-breathing results were generated.")

    columns = [
        "participant",
        "session",
        "experiment",
        "condition",
        "segment",
        "paced_resp_bpm",
        "paced_resp_hz",
        "block_start_s",
        "block_end_s",
        "analysis_start_s",
        "analysis_end_s",
        "transition_buffer_s",
        "crc_median",
        "crc_log_power",
        "crc_mean",
        "crc_sd",
        "wct_median",
        "wct_mean",
        "resp_rate_bpm",
        "n_timepoints",
        "n_valid_crc",
        "valid_fraction",
        "wct_valid_fraction",
        "rr_valid_fraction",
        "n_usable_leads",
        "coi_valid_fraction",
    ]

    df = df[[column for column in columns if column in df.columns]]

    df = df.sort_values(["segment", "condition", "participant"]).reset_index(drop=True)

    df["participant",]
    df.to_csv(output_path, index=False)

    print("\nDataset generated successfully.")
    print(f"Output: {output_path}")
    print(f"Participants: {df['participant'].nunique()}")
    print(f"Observations: {len(df)}")
    print(df.groupby("condition").size().to_string())

    return df


def main() -> None:
    """Generate the complete Paced-Breathing (PB) CRC analysis dataset."""
    output_path = RESULTS_FOLDER / "crc_pb_risrsa25_blocks.csv"

    generate_dataset(
        data_root=DATA_ROOT,
        experiment_name=EXPERIMENT_NAME,
        output_path=output_path,
        segment_duration_s=SEGMENT_DURATION,
        minimum_valid_fraction=MIN_VALID_FRACTION,
        transition_buffer_s=TRANSITION_BUFFER_SECONDS,
        resp_band=RESP_BAND,
    )


if __name__ == "__main__":
    main()
