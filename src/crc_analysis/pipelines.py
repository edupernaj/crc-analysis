from typing import Tuple

from pathlib import Path
from crc_analysis import features_extraction
from crc_analysis.input import DataLoaderEcg12
import crc_analysis.crc.wavelet as crc_wavelet
from crc_analysis.plotting import plot_crc, plot_rr_edr, plot_tau_di
import crc_analysis.rsa.wavelet as rsa_wavelet


def crc_assessment(
    data_root: Path,
    experiment_name: str,
    session_name: str,
    condition_name: str,
    fs_new: float,
    resp_band: Tuple[float, float],
    resp_freq: float,
    do_plot: bool = False,
):
    """Run the validated ECG-to-CRC pipeline for one session and condition.

    The pipeline loads and filters a standard 12-lead ECG, extracts a quality-checked
    EDR and timestamp-preserving RR series, computes wavelet CRC, masks HF summaries
    using the cone of influence, and derives phase/directionality traces. Plot objects
    are returned only when ``do_plot`` is true; numerical diagnostics remain available
    in the returned dictionaries regardless of plotting.

    Parameters
    ----------
    data_root, experiment_name, session_name, condition_name
        Recording location and identifiers understood by :class:`DataLoaderEcg12`.
    fs_new
        Uniform output sampling rate for EDR, RR, and wavelet inputs.
    resp_band
        Physiological respiration band used by EDR extraction.
    resp_freq
        Expected respiration frequency used to define the CRC HF summary.
    do_plot
        Whether to construct diagnostic figures.

    Returns
    -------
    dict
        Numerical pipeline outputs, quality diagnostics, CRC metadata, and optional figures.
    """
    # Load the validated, cached ECG condition.
    experiment = DataLoaderEcg12(experiment_name=experiment_name, data_root=data_root)
    condition_data = experiment[session_name][condition_name]
    filtered_data = condition_data.ecg

    # Extract EDR and timestamp-aligned RR intervals.
    edr, time_edr, resp_rate_bpm, feature_details = (
        features_extraction.edr_extraction_simple(
            ecg12=filtered_data,
            fs=condition_data.fs,
            output_fs=fs_new,
            resp_band=resp_band,
        )
    )
    rr_intervals = features_extraction.calculate_rr_intervals(
        r_peaks=feature_details["r_peaks"],
        time_edr=time_edr,
        fs=condition_data.fs,
    )
    edr_processed = features_extraction.edr_postprocessing(
        edr=edr,
        time_edr=time_edr,
    )

    # Calculate CRC and its frequency/phase summaries.
    crc_results = crc_wavelet.calculate_crc(
        rr_intervals=rr_intervals,
        edr=edr_processed,
        time_edr=time_edr,
        fs=fs_new,
    )
    energy_crc, avg_crc_hf, avg_wct_hf, crc_details = crc_wavelet.calculate_average(
        crc=crc_results["CRC"],
        wct=crc_results["wct"],
        freqs=crc_results["freqs"],
        resp_freq=resp_freq,
        coi=crc_results["coi"],
    )
    tau_score, di_score = crc_wavelet.calculate_phase(
        CRC=crc_results["CRC"],
        awct=crc_results["phase"],
        freqs=crc_results["freqs"],
        hf_band=crc_details["hf_band"],
        coi=crc_results["coi"],
    )

    # Construct plots only for interactive or batch visual inspection.
    if do_plot:
        fig_rr_edr = plot_rr_edr.plot_rr_edr(
            rr_int=rr_intervals,
            time_edr=time_edr,
            edr=edr_processed,
        )
        fig_crc = plot_crc.plot_crc(
            CRC=crc_results["CRC"],
            time_edr=time_edr,
            freqs=crc_results["freqs"],
            coi=crc_results["coi"],
            HF=crc_details["hf_band"],
            energy_crc=energy_crc,
            avg_CRC_HF=avg_crc_hf,
            session_name=session_name,
        )
        fig_tau_DI = plot_tau_di.plot_tau_di(
            tau=tau_score, DI=di_score, time=time_edr, session_name=session_name
        )
    else:
        fig_rr_edr = None
        fig_crc = None
        fig_tau_DI = None

    # Return all numerical outputs and optional figures in one structured result.
    return {
        "filtered_data": filtered_data,
        "edr": edr,
        "time_edr": time_edr,
        "resp_rate_bpm": resp_rate_bpm,
        "feature_details": feature_details,
        "rr_intervals": rr_intervals,
        "edr_processed": edr_processed,
        "fig_rr_edr": fig_rr_edr,
        "crc_results": crc_results,
        "energy_crc": energy_crc,
        "avg_crc_hf": avg_crc_hf,
        "avg_wct_hf": avg_wct_hf,
        "crc_details": crc_details,
        "tau_score": tau_score,
        "di_score": di_score,
        "fig_crc": fig_crc,
        "fig_tau_DI": fig_tau_DI,
    }

def rsa_assessment(
    data_root: Path,
    experiment_name: str,
    session_name: str,
    condition_name: str,
    fs_new: float,
    resp_band: Tuple[float, float],
    resp_freq: float,
    do_plot: bool = False,
) -> dict:
    """Estimate fixed-band respiratory HRV for one ECG recording.

    The ECG feature extractor supplies beat locations and an aligned time grid.
    Only the RR intervals enter the CWT at the resampled rate ``fs_new``.
    The returned median power trace uses the band around ``resp_freq`` (Hz)
    and masks unreliable edges using the cone of influence. Set ``do_plot``
    to return a diagnostic figure alongside the numerical results.
    """
    # Load validated, cached ECG condition
    experiment = DataLoaderEcg12(
        experiment_name=experiment_name,
        data_root=data_root
        )
    condition_data = experiment[session_name][condition_name]
    filtered_data = condition_data.ecg

    # Extract timestamp-aligned RR intervals
    edr, time, resp_rate_bpm, feature_details = features_extraction.edr_extraction_simple(
        ecg12=filtered_data,
        fs=condition_data.fs,
        output_fs=fs_new,
        resp_band=resp_band
    )

    rr_intervals = features_extraction.calculate_rr_intervals(
        r_peaks=feature_details["r_peaks"],
        time_edr=time,
        fs=condition_data.fs,
    )

    # Calculate CWT from RR intervals
    rsa_results = rsa_wavelet.calculate_rsa(
        rr_intervals=rr_intervals,
        time_rr=time,
        fs=fs_new
    )

    # Calculate energy RSA across frecuencies and median RSA for paced 
    # breathing frequency
    energy_rsa, median_rsa_hf, rsa_details = rsa_wavelet.calculate_median_rsa(
        rsa=rsa_results["power"],
        freqs=rsa_results["freqs"],
        resp_freq=resp_freq,
        coi=rsa_results["coi"]
    )

    # Use the same protocol annotations as the CRC figure.
    if do_plot:
        fig_rsa = plot_crc.plot_crc(
            CRC=rsa_results["power"],
            time_edr=time,
            freqs=rsa_results["freqs"],
            coi=rsa_results["coi"],
            HF=rsa_details["hf_band"],
            energy_crc=energy_rsa,
            avg_CRC_HF=median_rsa_hf,
            metric_label="RR wavelet power [ms²]",
            map_title="Respiratory HRV from RR intervals",
            session_name=session_name,
        )

    else:
        fig_rsa = None

    # Return all numerical outputs and optional figures in one structured
    # result

    return {
        "filtered_data": filtered_data,
        "edr": edr,
        "time_vector": time,
        "resp_rate_bpm": resp_rate_bpm,
        "feature_details": feature_details,
        "rr_intervals": rr_intervals,
        "rsa_results": rsa_results,
        "energy_rsa": energy_rsa,
        "median_rsa_hf": median_rsa_hf,
        "rsa_details": rsa_details,
        "fig_rsa": fig_rsa
    }
