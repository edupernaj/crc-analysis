# crc-analysis

This research repository provides wavelet analysis of cardiorespiratory coupling (CRC)
from aligned RR intervals and ECG-derived respiration (EDR), and respiratory
heart rate variability from RR intervals alone. The Python import name is
`crc_analysis`. The software is distributed under the MIT license.

## Installation

Use Python 3.14 or newer. From the repository root, run

```sh
python -m pip install .
```

Use `poetry install` for the experiment scripts, reporting dependencies and tests.

## Quickstart

The following example models three minutes of breathing at 12 breaths/min.
Supply finite, one-dimensional RR intervals in milliseconds and EDR samples
on the same uniform time grid in seconds. Here `fs` is the resampled signal
rate in Hz. Both signals must have nonzero variance.

```python
import numpy as np
from crc_analysis.crc.wavelet import calculate_crc
from crc_analysis.rsa.wavelet import calculate_rsa
from crc_analysis.plotting import plot_crc_spectrum

fs = 4  # Hz
time_s = np.arange(180 * fs) / fs
rng = np.random.default_rng(42)
edr = np.sin(2 * np.pi * 0.2 * time_s) + 0.2 * rng.normal(size=time_s.size)
rr_ms = 900 + 40 * edr + 15 * rng.normal(size=time_s.size)

crc = calculate_crc(rr_ms, edr, time_s, fs)
rsa = calculate_rsa(rr_ms, time_s, fs)
figure = plot_crc_spectrum(crc, time_s)
figure.savefig("crc-spectrum.png")
```

`crc["CRC"]` and `rsa["power"]` each have one row per frequency and one
column per timestamp. In this example both arrays have shape `(60, 720)`,
with a peak near 0.2 Hz. CRC standardizes each input over the full recording
and computes `abs(XWT)**2 * abs(WCT)`. The RR-only transform subtracts the
mean RR interval and preserves local wavelet power in ms².

The example saves `crc-spectrum.png` in the working directory.
The CRC figure pairs the colormap with the **mean CRC
over time at each frequency**, called `energy_crc` in the study pipelines.
Shading marks the cone-of-influence edge region on the map. The frequency
profile includes all finite timestamps.

## Research background

Cardiorespiratory coupling (CRC) is the reciprocal interaction between the cardiovascular and respiratory systems, reflecting a bidirectional synchronization of heart rate and breathing rhythms.  It is primarily mediated by the autonomic nervous system and brainstem networks, with respiratory sinus arrhythmia (RSA) being the most common manifestation, where heart rate increases during inspiration and decreases during expiration.

## Why was this package developed?

This package was started to analyse a series of experimental data collected within the framework of a HAW Hamburg Master’s thesis on **Strength of ECG-based cardio-respiratory coupling as autonomous system surrogate of tonic experimental pain**. The research programme/objective was:

* We start with **raw 12-lead ECG data** recorded while people are simply breathing (https://drks.de/search/de/trial/DRKS00034187/details).
* The package **cleans and prepares the ECG data** (filtering), then extracts two useful signals: **RR intervals** (the time between heartbeats) and **ECG-derived respiration** (information about breathing contained in the ECG).
* We use **wavelet analysis** to look at these signals in both **time and frequency**, to see *which rhythms are happening, when they happen, and whether the two signals behave similarly*.
* From this, we calculate **wavelet coherence**, which tells us where heart and breathing rhythms show a consistent relationship in time and frequency.
* We then calculate **Cardiorespiratory Coupling (CRC)**, a measure of how strongly heart activity and breathing are coupled — in simple terms, *how closely are the heart and breathing “working together”?*
* This coupling is thought to reflect **parasympathetic/autonomic regulation** — the brain and body’s ability to coordinate basic functions such as heart rate and breathing. This coordination may become weaker during conditions such as stress or pain.
* The main question we want to answer is therefore: **does CRC decrease during pain, and if so, by how much?**

## What is this package?

The package also provides ECG loading and filtering, feature extraction, and study-specific analysis pipelines. The repository scripts use those pipelines for batch processing, protocol-specific figures, and statistical reports.

## Work with the repository

From the [source repository](https://github.com/edupernaj/crc-analysis),
install the package, development tools and reporting dependencies with Poetry.
The `reports` dependency group supplies Statsmodels and Patsy for the study scripts.

```sh
poetry install
```

To format and lint the code:
```sh
poetry run ruff format
poetry run ruff check
```

To run the tests:
```sh
poetry run pytest
```

The study scripts require local recordings. The ECG pipelines assume a
250 Hz input sampling rate. With the appropriate dataset and session selected, run

```sh
poetry run python scripts/crc_assessment.py
```

## RIS RSA25 paced breathing

Place semicolon-delimited ECG recordings under `data/RIS RSA 25/p#/t0/` or
`t1/`, one recording per visit folder. The reader detects standard 12-lead
and three-channel R/M/L exports from the headers. Both visits follow seven
one-minute stages at 6, 8, 10, 12, 14, 16 and 18 breaths/min.

Run these commands from the repository root:

```sh
poetry run python scripts/crc_assessment_risrsa25.py
poetry run python scripts/generate_results_risrsa25.py
poetry run python scripts/statistical_analysis_compute_risrsa25.py
```

The first script plots one configured recording, including the CRC ridge and
median CRC in the paced band. The second writes per-recording and combined
time-series CSVs. The third summarizes each stage after trimming five seconds
from each end and reports the natural log of its median CRC. Results and
failure logs are under `output_RISRSA25/results/`, with figures under
`output_RISRSA25/plots/`.

## Respiratory HRV from RR intervals alone

The RSA module estimates RR variability at selected respiratory frequencies.
CRC uses RR intervals and ECG-derived respiration together. The RR-only
estimate uses the prescribed or supplied respiratory frequency to select
wavelet bins. Independent respiration data are needed to establish that the
participant actually followed the breathing target.

This example simulates seven one-minute stages with a continuous respiratory phase.

```python
import numpy as np
from crc_analysis.rsa.wavelet import calculate_rsa, calculate_median_incremental_respfreq

fs = 4
targets_hz = np.arange(6, 19, 2) / 60
frequency = np.repeat(targets_hz, 60 * fs)
time = np.arange(frequency.size) / fs
phase = 2 * np.pi * np.cumsum(frequency) / fs
rr = calculate_rsa(900 + 40 * np.sin(phase), time, fs)
paced_power = calculate_median_incremental_respfreq(
    rr["power"], rr["freqs"], time, targets_hz
)
```

The complex Morlet coefficients are available as `rr["CWT"]`. Local power
uses both quadratures: `abs(CWT)**2 = CWT.real**2 + CWT.imag**2`. The
paced trace takes the median local power within ±0.04 Hz at each timestamp,
with NaN outside the schedule. It measures local wavelet power in ms²;
band-integrated HRV variance requires a separate scale-weighted calculation.
The fixed-target helper `calculate_median_rsa` accepts the cone of influence
for edge masking. The paced trace and ridge leave edge evaluation to the
caller using `rr["coi"]`.
