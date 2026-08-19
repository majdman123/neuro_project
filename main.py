import mne
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# --- Load data ---
sample_data_folder = mne.datasets.sample.data_path()
sample_data_raw_file = sample_data_folder / "MEG" / "sample" / "sample_audvis_raw.fif"

# Load a copy for finding events (before we drop the stim channel)
raw_for_events = mne.io.read_raw_fif(sample_data_raw_file)
events = mne.find_events(raw_for_events, stim_channel='STI 014')
print('Number of events found:', len(events))
print('Event IDs:', np.unique(events[:, 2]))

# Load EEG-only copy for actual signal processing
raw = mne.io.read_raw_fif(sample_data_raw_file)
raw.pick(picks="eeg")
raw.drop_channels(["EEG 053"])  # remove the bad channel we saw earlier

# --- Epoch around real stimulus events ---
event_id = {
    'auditory/left': 1,
    'auditory/right': 2,
    'visual/left': 3,
    'visual/right': 4,
    'smiley': 5,
    'button': 32
}

event_epochs = mne.Epochs(raw, events, event_id=event_id,
                           tmin=-0.2, tmax=0.5,
                           baseline=(None, 0), preload=True)
print(event_epochs)

# Keep only auditory and visual epochs (drop smiley/button — too few samples)
event_epochs = event_epochs['auditory', 'visual']

# --- Compute band power per channel (keeps spatial info) ---
bands = {
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (12, 30),
}

psds, freqs = event_epochs.compute_psd(fmin=1, fmax=40, verbose=False).get_data(return_freqs=True)
print("PSD data shape:", psds.shape)

features_list = []
for band_name, (fmin, fmax) in bands.items():
    band_mask = (freqs >= fmin) & (freqs <= fmax)
    band_power = psds[:, :, band_mask].mean(axis=2)  # average over freq bins only -> (n_epochs, n_channels)
    features_list.append(band_power)

features = np.concatenate(features_list, axis=1)  # shape: (n_epochs, n_channels * n_bands)
print("Feature matrix shape:", features.shape)

# --- Build labels: 0 = auditory, 1 = visual ---
id_to_condition = {v: k for k, v in event_epochs.event_id.items()}
labels = np.array([0 if 'auditory' in id_to_condition[eid] else 1
                    for eid in event_epochs.events[:, 2]])
print("Label counts — auditory (0):", np.sum(labels == 0), "| visual (1):", np.sum(labels == 1))

# --- Train/test split + scaling ---
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Train classifier ---
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# --- Evaluate ---
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['auditory', 'visual']))
# --- Topographic visualization of feature importance ---
import matplotlib.pyplot as plt

n_channels = len(event_epochs.ch_names)  # should be 59
band_names = list(bands.keys())  # ['theta', 'alpha', 'beta']

# clf.coef_ has shape (1, 177) -> one row since it's binary classification
coefs = clf.coef_[0]

# Reshape back into (n_channels, n_bands) -- remember we built features as
# concatenated [theta_ch1..chN, alpha_ch1..chN, beta_ch1..chN]
coefs_per_band = coefs.reshape(len(band_names), n_channels)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for i, band_name in enumerate(band_names):
    im, _ = mne.viz.plot_topomap(
        coefs_per_band[i], event_epochs.info, axes=axes[i], show=False
    )
    axes[i].set_title(f"{band_name} coefficients")

fig.suptitle("Which channels drive auditory (blue) vs visual (red) classification")
plt.tight_layout()
plt.savefig("topomap_importance.png", dpi=150)
plt.show()
print("Saved topomap_importance.png")
# --- Cross-validation for a more robust accuracy estimate ---
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

# Bundle scaling + classifier into one pipeline so scaling happens
# fresh within each fold (avoids leaking test data into training)
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000))
])

# Stratified so each fold keeps the ~50/50 auditory/visual balance
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(pipeline, features, labels, cv=cv, scoring='accuracy')

print("Fold accuracies:", scores)
print(f"Mean accuracy: {scores.mean():.3f}  (+/- {scores.std():.3f})")