"""Fit the RIS RSA 25 timestamp-level respHRV mixed-effects model.

Run from the repository root after generate_results_crc_rsa.py. The model
uses log paced-band RR wavelet power, a visit-by-rate interaction, a
participant random intercept, and AR(1) residuals within each pacing stage
of each recording. Breathing rate also identifies protocol stage because
all visits use the same ascending sequence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
from pycwt import Morlet
from scipy import optimize, stats
from statsmodels.regression.mixed_linear_model import MixedLM, MixedLMParams
from statsmodels.stats.multitest import multipletests

from crc_analysis.rsa.wavelet.average import PACED_BAND_HALF_WIDTH_HZ

RATES_BPM = tuple(range(6, 19, 2))
VISITS = ("t0", "t1")
SAMPLE_PERIOD = 0.25
STAGE_DURATION = 60
TRANSITION_BUFFER = 5
MIN_VALID_FRACTION = 0.80
FIXED_EFFECTS = "C(visit) * C(rate_bpm)"
INPUT_DIR = Path("output_RespHRV/crc_rsa_risrsa25_comparison")
OUTPUT_DIR = Path("output_RespHRV/statistical_analysis_risrsa25")


def read_recording(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return eligible timestamp observations and per-stage coverage."""
    columns = ["session_id", "condition", "time_s", "median_rr_wavelet_power_ms2"]
    recording = pd.read_csv(path, usecols=columns, dtype={"session_id": "string"})
    participants = recording["session_id"].unique()
    visits = recording["condition"].unique()
    time = recording["time_s"].to_numpy(dtype=float)
    power = recording["median_rr_wavelet_power_ms2"].to_numpy(dtype=float)
    if (
        len(participants) != 1
        or pd.isna(participants[0])
        or not participants[0].strip()
        or len(visits) != 1
        or visits[0] not in VISITS
        or time.size < 2
        or not np.isfinite(time).all()
        or not np.allclose(np.diff(time), SAMPLE_PERIOD, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            f"{path}: expected one participant/visit on a uniform 4 Hz grid."
        )

    sample = np.arange(time.size)
    # Reconstruct the PyCWT cone of influence on the full exported grid.
    # It gives the maximum reliable Fourier period at each timestamp.
    mother = Morlet(6)
    coi = (
        mother.flambda()
        * mother.coi()
        * SAMPLE_PERIOD
        * (np.minimum(sample, sample[::-1]) + 0.5)
    )
    expected_count = round((STAGE_DURATION - 2 * TRANSITION_BUFFER) / SAMPLE_PERIOD)
    observations = []
    coverage = []
    for stage, rate in enumerate(RATES_BPM):
        labels = {"participant": participants[0], "visit": visits[0], "rate_bpm": rate}
        start = stage * STAGE_DURATION
        inside = (time >= start + TRANSITION_BUFFER) & (
            time < start + STAGE_DURATION - TRANSITION_BUFFER
        )
        reliable = inside & (coi >= 1 / (rate / 60 - PACED_BAND_HALF_WIDTH_HZ))
        valid = reliable & np.isfinite(power) & (power > 0)
        n_window, n_reliable, n_valid = (
            int(mask.sum()) for mask in (inside, reliable, valid)
        )
        if n_window != expected_count:
            status = "incomplete_window"
        elif not n_reliable or n_valid / n_reliable < MIN_VALID_FRACTION:
            status = "insufficient_valid_power"
        else:
            status = "retained"
            observations.append(
                pd.DataFrame(
                    {
                        **labels,
                        "sample": sample[valid],
                        "time_s": time[valid],
                        "power_ms2": power[valid],
                        "log_power": np.log(power[valid]),
                    }
                )
            )
        coverage.append(
            {
                **labels,
                "n_window": n_window,
                "n_inside_coi": n_reliable,
                "n_positive_finite": n_valid,
                "status": status,
            }
        )
    data = (
        pd.concat(observations, ignore_index=True) if observations else pd.DataFrame()
    )
    return data, pd.DataFrame(coverage)


def whiten_stages(
    values: np.ndarray, sample_gaps: np.ndarray, phi: float
) -> tuple[np.ndarray, float]:
    """Apply the inverse AR(1) Cholesky factor, returning its log determinant."""
    within_stage = sample_gaps > 0
    indices = np.flatnonzero(within_stage)
    correlations = phi ** sample_gaps[indices]
    innovations = 1 - correlations**2
    whitened = values.copy()
    whitened[indices] = (
        values[indices] - correlations[:, None] * values[indices - 1]
    ) / np.sqrt(innovations[:, None])
    return whitened, -0.5 * float(np.log(innovations).sum())


def fit_model(
    observations: pd.DataFrame, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Profile the original-scale REML likelihood using statsmodels MixedLM."""
    groups = observations["participant"].to_numpy()
    block = observations.groupby(
        ["participant", "visit", "rate_bpm"], sort=False
    ).ngroup()
    new_stage = np.r_[True, np.diff(block) != 0]
    sample_gaps = np.diff(observations["sample"].to_numpy(), prepend=0)
    sample_gaps[new_stage] = 0
    # Apply the same transformation to y, X, and the random-intercept design Z.
    values = np.column_stack((observations["log_power"], design, np.ones(len(groups))))

    def conditional_model(phi: float) -> tuple[MixedLM, float]:
        transformed, log_jacobian = whiten_stages(values, sample_gaps, phi)
        model = MixedLM(
            transformed[:, 0],
            transformed[:, 1:-1],
            groups=groups,
            exog_re=transformed[:, -1:],
        )
        model.reml = True
        model.cov_pen = None
        return model, log_jacobian

    def negative_loglike(parameters: np.ndarray) -> float:
        phi = float(np.tanh(parameters[0]))
        model, log_jacobian = conditional_model(phi)
        # MixedLM profiles out the fixed effects and residual variance. The
        # remaining covariance parameter is the random-to-residual SD ratio.
        loglike = model.loglike(np.exp(parameters[1:]))
        return -(loglike + log_jacobian)

    # Transform phi and the SD ratio so trial values stay in the valid range.
    phi_limit = np.arctanh(1 - 1e-8)
    result = optimize.minimize(
        negative_loglike,
        x0=np.array([np.arctanh(0.9), 0.0]),
        method="Powell",
        bounds=[(-phi_limit, phi_limit), (-10, 10)],
        options={"xtol": 1e-8, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"REML optimization failed: {result.message}")

    phi = float(np.tanh(result.x[0]))
    model, _ = conditional_model(phi)
    cov_re_unscaled = np.array([[np.exp(2 * result.x[1])]])
    no_variance_components = np.empty(0)
    fixed, singular = model.get_fe_params(cov_re_unscaled, no_variance_components)
    if singular:
        raise RuntimeError(
            "The fixed effects could not be estimated from the fitted covariance."
        )
    residual_variance = model.get_scale(fixed, cov_re_unscaled, no_variance_components)
    params = MixedLMParams.from_components(fe_params=fixed, cov_re=cov_re_unscaled)
    hessian, _ = model.hessian(params)
    # The fixed-effect information block gives the GLS covariance conditional
    # on the fitted variance and serial correlation parameters.
    n_fixed = fixed.size
    fixed_cov = np.linalg.inv(-hessian[:n_fixed, :n_fixed])
    participant_sd = float(np.sqrt(cov_re_unscaled[0, 0] * residual_variance))
    return (
        fixed,
        fixed_cov,
        phi,
        participant_sd,
        float(np.sqrt(residual_variance)),
        -result.fun,
    )


def visit_contrasts(design_info, fixed: np.ndarray, cov: np.ndarray) -> pd.DataFrame:
    """Estimate t1/t0 power ratios and Holm-adjusted Wald p-values by rate."""
    grid = pd.MultiIndex.from_product(
        [VISITS, RATES_BPM], names=["visit", "rate_bpm"]
    ).to_frame(index=False)
    (design,) = build_design_matrices([design_info], grid)
    n_rates = len(RATES_BPM)
    contrasts = np.asarray(design[n_rates:] - design[:n_rates])
    estimates = contrasts @ fixed
    se = np.sqrt(((contrasts @ cov) * contrasts).sum(axis=1))
    margin = stats.norm.ppf(0.975) * se
    p_values = 2 * stats.norm.sf(np.abs(estimates / se))
    return pd.DataFrame(
        {
            "rate_bpm": RATES_BPM,
            "log_difference": estimates,
            "std_error": se,
            "power_ratio_t1_t0": np.exp(estimates),
            "ratio_ci95_lower": np.exp(estimates - margin),
            "ratio_ci95_upper": np.exp(estimates + margin),
            "p_value": p_values,
            "p_value_holm": multipletests(p_values, method="holm")[1],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path, default=INPUT_DIR)
    parser.add_argument("output_dir", nargs="?", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    paths = sorted(
        path
        for path in args.input_dir.glob("session_*.csv")
        if path.stem.rsplit("_", 1)[-1] in VISITS
    )
    if not paths:
        raise FileNotFoundError(
            f"No RIS RSA 25 recording CSVs in {args.input_dir}. "
            "Run scripts/generate_results_crc_rsa.py first."
        )
    blocks, coverage_frames = zip(
        *(read_recording(path) for path in paths), strict=True
    )
    coverage = pd.concat(coverage_frames, ignore_index=True)
    if coverage.duplicated(["participant", "visit", "rate_bpm"]).any():
        raise ValueError("Multiple CSVs contain the same participant and visit.")
    observations = pd.concat(blocks, ignore_index=True)
    if observations.empty or observations["participant"].nunique() < 2:
        raise ValueError(
            "The model requires usable observations from at least two participants."
        )
    cells = pd.crosstab(observations["visit"], observations["rate_bpm"]).reindex(
        index=VISITS, columns=RATES_BPM, fill_value=0
    )
    if (cells == 0).any().any():
        raise ValueError("The interaction requires data in every visit-by-rate cell.")

    design = dmatrix(FIXED_EFFECTS, observations)
    fixed, cov, phi, participant_sd, residual_sd, loglike = fit_model(
        observations, np.asarray(design)
    )
    contrasts = visit_contrasts(design.design_info, fixed, cov)
    se = np.sqrt(np.diag(cov))
    coefficients = pd.DataFrame(
        {
            "estimate": fixed,
            "std_error": se,
            "z": fixed / se,
            "p_value": 2 * stats.norm.sf(np.abs(fixed / se)),
        },
        index=design.design_info.column_names,
    )
    interaction = design.design_info.slice("C(visit):C(rate_bpm)")
    effects = fixed[interaction]
    wald = effects @ np.linalg.solve(cov[interaction, interaction], effects)
    df = effects.size
    participant_visits = pd.crosstab(observations["participant"], observations["visit"])
    paired = (participant_visits > 0).all(axis=1).sum()
    cohort = (
        f"{len(observations)} timestamps from {len(participant_visits)} participants "
        f"({paired} with both visits)."
    )
    summary = (
        f"{cohort}\n"
        f"Outcome: log paced-band RR wavelet power in ms^2.\n"
        f"Fixed effects: {FIXED_EFFECTS}. Reference: t0 at 6 breaths/min.\n"
        "Breathing rate and protocol stage share the same fixed order.\n"
        "Participant random intercept, with AR(1) residuals within each visit/stage.\n"
        "Missing visit exports are recorded by the upstream batch in failures.csv.\n"
        f"REML log likelihood: {loglike:.6f}\n"
        f"Participant SD: {participant_sd:.6f}\n"
        f"Marginal residual SD: {residual_sd:.6f}\n"
        f"AR(1) phi at lag 0.25 s: {phi:.8f}\n\n"
        f"{coefficients.to_string(float_format=lambda value: f'{value:.6g}')}\n\n"
        f"Joint visit-by-rate Wald test: chi-square({df}) = {wald:.6g}, "
        f"p = {stats.chi2.sf(wald, df):.6g}\n"
        "Wald inference uses the fixed-effect covariance at the fitted covariance parameters.\n"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.output_dir / "stage_coverage.csv", index=False)
    observations.to_csv(args.output_dir / "model_observations.csv", index=False)
    contrasts.to_csv(args.output_dir / "visit_contrasts.csv", index=False)
    (args.output_dir / "model_summary.txt").write_text(summary, encoding="utf-8")
    print(f"{cohort}\nResults written to {args.output_dir}")


if __name__ == "__main__":
    main()
