from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from crc_analysis.pipelines import crc_assessment, rsa_assessment
from crc_analysis.plotting.plot_crc_rsa import plot_crc_rsa

EXPERIMENT_NAME = "DRKS00034187"
SESSION_NAME = "2"
CONDITION_NAME = "CPT mit PB ohne Thermometer + Pumpe"

FS_NEW = 4  # Uniform output rate for EDR, RR and wavelet extraction
RESP_BAND = (0.05, 0.6)
RESP_FREQ = 0.2  # Protocol paced breathing respiratory frequency in Hz.

OUTPUT_FOLDER = Path("output_RespHRV")
OUTPUT_FOLDER.mkdir(exist_ok=True)
PLOTS_FOLDER = OUTPUT_FOLDER.joinpath("plots")
PLOTS_FOLDER.mkdir(exist_ok=True)
results_crc_FOLDER = OUTPUT_FOLDER.joinpath("results_crc")
results_crc_FOLDER.mkdir(exist_ok=True)


def _save_fig(fig: Figure, file_name: str):
    """Save a diagnostic figure and release it from the Matplotlib registry."""
    if fig is None:
        return
    fig.savefig(PLOTS_FOLDER.joinpath(file_name), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Process the configured example session and save diagnostic figures"""

    results_crc = crc_assessment(
        data_root=Path("data"),
        experiment_name=EXPERIMENT_NAME,
        session_name=SESSION_NAME,
        condition_name=CONDITION_NAME,
        fs_new=FS_NEW,
        resp_band=RESP_BAND,
        resp_freq=RESP_FREQ,
        do_plot=True,
    )

    print("CRC RESULTS")
    print("\nFiltered data shape:", results_crc["filtered_data"].shape)

    print("\nExtracted features (EDR and RR intervals):")
    print(" - EDR shape:", results_crc["edr"].shape)
    print(" - EDR times shape:", results_crc["time_edr"].shape)
    print(" - Respiration rate (BPM):", results_crc["resp_rate_bpm"])
    print(" - RR intervals shape:", results_crc["rr_intervals"].shape)
    print(" - Processed EDR shape:", results_crc["edr_processed"].shape)
    _save_fig(results_crc["fig_rr_edr"], f"RR_EDR_plot_session{SESSION_NAME}.png")

    print("\nCRC metric:")
    print(" - CRC result keys:", results_crc["crc_results"].keys())
    print(" - CRC shape", results_crc["crc_results"]["CRC"].shape)
    print(" - Energy CRC shape:", results_crc["energy_crc"].shape)
    print(" - Average CRC (HF):", results_crc["avg_crc_hf"].shape)
    print(" - Details keys:", results_crc["crc_details"].keys())
    print(" - HF band:", results_crc["crc_details"]["hf_band"])
    print(" - tau shape; ", results_crc["tau_score"].shape)
    print(" - DI shape: ", results_crc["di_score"].shape)
    _save_fig(results_crc["fig_crc"], f"CRC_session{SESSION_NAME}.png")
    _save_fig(results_crc["fig_tau_DI"], f"tau_DI_session{SESSION_NAME}.png")

    print("")

    results_rsa = rsa_assessment(
        data_root=Path("data"),
        experiment_name=EXPERIMENT_NAME,
        session_name=SESSION_NAME,
        condition_name=CONDITION_NAME,
        fs_new=FS_NEW,
        resp_band=RESP_BAND,
        resp_freq=RESP_FREQ,
        do_plot=True,
    )

    print("RESP-HRV RESULTS")
    print("\nFiltered data shape:", results_rsa["filtered_data"].shape)

    print("\nExtracted features (EDR and RR intervals):")
    print(" - EDR shape:", results_rsa["edr"].shape)
    print(" - EDR times shape:", results_rsa["time_vector"].shape)
    print(" - Respiration rate (BPM):", results_rsa["resp_rate_bpm"])
    print(" - RR intervals shape:", results_rsa["rr_intervals"].shape)

    print("\nRSA metric:")
    print(" - RSA result keys:", results_rsa["rsa_results"].keys())
    print(" - RSA power shape", results_rsa["rsa_results"]["power"].shape)
    print(" - Energy RSA shape:", results_rsa["energy_rsa"].shape)
    print(" - Median RSA (HF):", results_rsa["median_rsa_hf"].shape)
    print(" - Details keys:", results_rsa["rsa_details"].keys())
    print(" - HF band:", results_rsa["rsa_details"]["hf_band"])

    _save_fig(results_rsa["fig_rsa"], f"RSA_session{SESSION_NAME}.png")
    comparison = plot_crc_rsa(
        results_crc,
        results_rsa,
        title=f"{EXPERIMENT_NAME} · Session {SESSION_NAME} · {CONDITION_NAME}",
    )
    _save_fig(comparison, f"CRC_RSA_session{SESSION_NAME}.png")

    print("")


if __name__ == "__main__":
    main()
