# EEG Auditory vs. Visual Classification

A self-directed computational neuroscience project exploring whether EEG signals
can distinguish auditory from visual stimulus processing, using Python and MNE.

## Overview

This project uses the MNE-Python sample dataset (MEG/EEG recordings from a subject
presented with auditory tones and visual checkerboard stimuli) to build a classifier
that separates auditory and visual trials based on spectral power features.

## Pipeline

1. **Data loading** — raw EEG/MEG signal loaded via `mne.io.read_raw_fif`
2. **Event extraction** — stimulus/response events pulled with `mne.find_events`
   (320 events: auditory left/right, visual left/right, smiley, button press)
3. **Epoching** — event-locked epochs (-0.2s to 0.5s) with baseline correction
4. **Feature extraction** — per-channel theta, alpha, and beta band power computed
   for each epoch (289 epochs x 177 features)
5. **Classification** — logistic regression distinguishing auditory vs. visual
   trials, evaluated with 5-fold cross-validation
6. **Visualization** — topographic maps of classifier coefficients per frequency
   band, showing spatial patterns across the scalp

## Results

- Single train/test split accuracy: 77.6%
- 5-fold cross-validated accuracy: 70.6% (+/- 3.6%)
- Alpha and theta band coefficients cluster over posterior/occipital sites for
  visual classification, consistent with known visual cortex alpha physiology
- Beta band patterns were noisier and less spatially coherent

## Data

Uses the MNE-Python sample dataset, downloaded automatically via:

```python
import mne
mne.datasets.sample.data_path()
```

Data files are not included in this repo due to size; running the code above
will fetch them (~1.5-2GB) into `~/mne_data/`.

## Requirements

```bash
pip install mne scikit-learn numpy matplotlib
```

## Usage

```bash
python main.py
```
