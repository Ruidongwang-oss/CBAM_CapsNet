# CBAM-CapsNet for EEG Emotion Recognition

Reproducibility-oriented TensorFlow implementation of the manuscript model:

**An Attention-Enhanced Capsule Network for EEG-Based Emotion Recognition with Potential Implications for Mental Health Monitoring**

The project implements:

- DEAP and SEED preprocessing;
- four-band differential entropy features (theta, alpha, beta, gamma);
- 8 x 9 electrode-topology mapping;
- three-layer convolutional feature extraction;
- channel and spatial attention (CBAM);
- primary capsules, dynamic routing, and emotion capsules;
- conventional and global squashing;
- subject-dependent trial-level five-fold evaluation;
- leave-one-subject-out cross-subject evaluation;
- fine-grained ablation variants;
- attention-map visualization;
- parameter/FLOP profiling.

## Important reproducibility note

The code implements the architecture and evaluation procedures described in the revised manuscript. Dataset files, trained weights, and numerical tables are not bundled. Final manuscript values must be produced by running this project on the authors' licensed copies of DEAP and SEED. Do not treat placeholder or previously drafted values as measured outputs.

## 1. Environment

Recommended: Python 3.10, CUDA-compatible TensorFlow, and an NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate cbam-capsnet-eeg
```

or

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 2. Dataset layout

Datasets are not redistributed. Obtain them from their official providers and comply with their access terms.

```text
data/
  raw/
    DEAP/
      data_preprocessed_python/
        s01.dat
        ...
        s32.dat
    SEED/
      Preprocessed_EEG/
        label.mat
        1_*.mat
        ...
  processed/
```

## 3. Prepare DEAP

```bash
python -m cbam_capsnet_eeg.prepare_deap \
  --input data/raw/DEAP/data_preprocessed_python \
  --output data/processed/deap
```

Each participant file contains `X`, `valence`, `arousal`, `va`, `trial`, `segment`, and `subject`.

The default binary threshold is `score >= 5`. This preserves all 40 trials and gives 4,800 windows per participant with 0.5-s non-overlapping segmentation. Change `--threshold-mode` only if the manuscript and all reported results are updated consistently.

## 4. Prepare SEED

```bash
python -m cbam_capsnet_eeg.prepare_seed \
  --input data/raw/SEED/Preprocessed_EEG \
  --output data/processed/seed
```

The loader supports the common SEED preprocessed MATLAB layout containing `label.mat` and trial variables whose names end in `eeg1`, `eeg2`, ..., `eeg15`.

## 5. Subject-dependent evaluation

Trial-level grouping prevents windows from the same trial entering both training and testing folds.

```bash
python -m cbam_capsnet_eeg.train_subject_dependent \
  --dataset deap \
  --data data/processed/deap \
  --task valence \
  --variant cbam_capsnet_global \
  --output outputs/deap_valence_subject_dependent
```

Supported DEAP tasks: `valence`, `arousal`, `va`.

SEED example:

```bash
python -m cbam_capsnet_eeg.train_subject_dependent \
  --dataset seed \
  --data data/processed/seed \
  --task seed \
  --variant cbam_capsnet_global \
  --output outputs/seed_subject_dependent
```

## 6. Cross-subject LOSO evaluation

```bash
python -m cbam_capsnet_eeg.train_loso \
  --dataset deap \
  --data data/processed/deap \
  --task valence \
  --variant cbam_capsnet_global \
  --output outputs/deap_valence_loso
```

```bash
python -m cbam_capsnet_eeg.train_loso \
  --dataset seed \
  --data data/processed/seed \
  --task seed \
  --variant cbam_capsnet_global \
  --output outputs/seed_loso
```

## 7. Ablation variants

- `cnn`
- `cbam_cnn`
- `capsnet`
- `ca_capsnet`
- `sa_capsnet`
- `cbam_capsnet_conventional`
- `cbam_capsnet_global`

Run the manuscript-focused ablations:

```bash
python -m cbam_capsnet_eeg.run_ablations \
  --dataset deap \
  --data data/processed/deap \
  --task valence \
  --output outputs/ablation_deap_valence
```

## 8. Attention visualization

Use a trained fold model and the corresponding test indices:

```bash
python -m cbam_capsnet_eeg.visualize_attention \
  --model outputs/deap_valence_subject_dependent/subject_01/fold_1/best.keras \
  --dataset-file data/processed/deap/subject_01.npz \
  --indices outputs/deap_valence_subject_dependent/subject_01/fold_1/test_indices.npy \
  --task valence \
  --output outputs/figures/deap_valence_attention.png
```

The script averages spatial attention only across correctly classified test samples and uses a common 0-1 scale.

## 9. Complexity profiling

```bash
python -m cbam_capsnet_eeg.profile_model \
  --num-classes 2 \
  --variant cbam_capsnet_global
```

## 10. Output files

Each fold stores:

- `best.keras`: best validation checkpoint;
- `history.csv`: epoch-level training log;
- `metrics.json`: accuracy, macro-precision, macro-recall, macro-F1;
- `predictions.csv`: labels and predictions;
- `test_indices.npy`: exact held-out samples;
- `split_manifest.json`: subjects/trials assigned to each split.

The experiment root stores `summary.csv` and `summary.json`.

## 11. Zenodo deposition

See `ZENODO_UPLOAD_GUIDE.md`. After publication on Zenodo, replace the placeholder in `CODE_AVAILABILITY.txt` with the assigned DOI URL.

## 12. Scope

This repository evaluates EEG emotion recognition. DEAP and SEED do not contain family educational background, adolescent-specific clinical cohorts, validated mental-health scale scores, or longitudinal clinical outcomes. The code does not implement direct clinical mental-health assessment.
