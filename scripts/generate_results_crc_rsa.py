"""Generate paired CRC and respiratory HRV results for the RIS RSA 25 protocol.

Run from the repository root with python scripts/generate_results_crc_rsa.py.
For each participant, save a comparison figure and aligned time series for
each available t0 and t1 recording. The breathing target rises by two
breaths/min every minute from 6 to 18 breaths/min.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from crc_analysis.input import DataLoaderEcg12
from crc_analysis.pipelines_risrsa25 import (
    crc_assessment_risrsa25,
    rsa_assessment_risrsa25,
)
from crc_analysis.plotting.plot_crc_rsa import plot_crc_rsa_risrsa25


EXPERIMENT = "RIS RSA 25"
CONDITIONS = ("t0", "t1")
PACED_TARGETS_HZ = tuple(bpm / 60 for bpm in range(6, 19, 2))


def process_session(
    session: str, condition: str, data_root: Path, output: Path
) -> None:
    """Save the comparison figure and one row per aligned timestamp for a session."""
    options = dict(
        data_root=data_root,
        experiment_name=EXPERIMENT,
        session_name=session,
        condition_name=condition,
        fs_new=4,
        resp_band=(0.05, 0.6),
        resp_freqs_band=PACED_TARGETS_HZ,
        do_plot=False,
    )
    crc = crc_assessment_risrsa25(**options)
    rsa = rsa_assessment_risrsa25(**options)
    fig = plot_crc_rsa_risrsa25(
        crc, rsa, title=f"{EXPERIMENT} · Session {session} · {condition}"
    )
    try:
        fig.savefig(output / f"session_{session}_{condition}.png", dpi=160)
    finally:
        plt.close(fig)

    # Keep timestamps beyond the seven paced minutes, with their NaN medians.
    pd.DataFrame(
        {
            "session_id": session,
            "condition": condition,
            "xwt_method": crc["crc_results"]["xwt_method"],
            "time_s": crc["time_edr"],
            "median_crc_respband": crc["median_crc_resp"],
            "median_rr_wavelet_power_ms2": rsa["median_rsa_resp"],
        }
    ).to_csv(output / f"session_{session}_{condition}.csv", index=False, na_rep="NaN")


def main() -> int:
    """Visit every discovered participant and report individual failures after the batch."""
    data_root = Path("data")
    output = Path("output_RespHRV") / "crc_rsa_risrsa25_comparison"
    output.mkdir(parents=True, exist_ok=True)
    experiment = DataLoaderEcg12(EXPERIMENT, data_root)
    failures = []
    available = 0
    saved = 0
    for session in experiment.sessions:
        for condition in CONDITIONS:
            if condition not in experiment[session].conditions:
                failures.append(
                    (session, condition, "MissingCondition", "Folder absent")
                )
                continue
            available += 1
            try:
                process_session(session, condition, data_root, output)
            except Exception as exc:
                # A failed recording must not prevent processing its participant's next visit.
                failures.append((session, condition, type(exc).__name__, str(exc)))
                print(f"{session}/{condition} failed: {exc}", flush=True)
            else:
                saved += 1

    pd.DataFrame(
        failures, columns=["session_id", "condition", "error_type", "error"]
    ).to_csv(output / "failures.csv", index=False)
    missing = len(experiment.sessions) * len(CONDITIONS) - available
    print(
        f"Saved {saved}/{available} available recordings in {output}. "
        f"Missing visits: {missing}."
    )
    return int(saved != available or available == 0)


if __name__ == "__main__":
    raise SystemExit(main())
