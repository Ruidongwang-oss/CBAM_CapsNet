# CBAM-CapsNet EEG情绪识别代码工程说明

本工程按照修订稿的方法部分实现，包含DEAP/SEED预处理、四频带微分熵、8×9电极拓扑、CBAM-CapsNet、被试内trial级五折、LOSO跨被试、消融实验、注意力热图以及参数量/FLOPs统计。

## 快速使用

### 1. 安装环境

```bash
conda env create -f environment.yml
conda activate cbam-capsnet-eeg
```

### 2. 准备DEAP

```bash
python -m cbam_capsnet_eeg.prepare_deap \
  --input data/raw/DEAP/data_preprocessed_python \
  --output data/processed/deap
```

### 3. 准备SEED

```bash
python -m cbam_capsnet_eeg.prepare_seed \
  --input data/raw/SEED/Preprocessed_EEG \
  --output data/processed/seed
```

### 4. 被试内五折实验

```bash
python -m cbam_capsnet_eeg.train_subject_dependent \
  --dataset deap --data data/processed/deap --task valence \
  --variant cbam_capsnet_global \
  --output outputs/deap_valence_subject_dependent
```

### 5. LOSO跨被试实验

```bash
python -m cbam_capsnet_eeg.train_loso \
  --dataset deap --data data/processed/deap --task valence \
  --variant cbam_capsnet_global \
  --output outputs/deap_valence_loso
```

### 6. 细粒度消融实验

```bash
python -m cbam_capsnet_eeg.run_ablations \
  --dataset deap --data data/processed/deap --task valence \
  --output outputs/ablation_deap_valence
```

### 7. 汇总消融结果

```bash
python -m cbam_capsnet_eeg.aggregate_results \
  --input outputs/ablation_deap_valence \
  --output outputs/ablation_deap_valence_table.csv
```

### 8. 生成真实注意力图

```bash
python -m cbam_capsnet_eeg.visualize_attention \
  --model outputs/deap_valence_subject_dependent/subject_01/fold_1/best.keras \
  --dataset-file data/processed/deap/subject_01.npz \
  --indices outputs/deap_valence_subject_dependent/subject_01/fold_1/test_indices.npy \
  --task valence \
  --output outputs/figures/deap_valence_attention.png
```

## 注意

1. 工程不包含DEAP或SEED原始数据，请按数据提供方许可自行下载。
2. 论文表格中的最终数值必须由本工程真实运行结果生成。
3. 生成Zenodo DOI的步骤见 `ZENODO_UPLOAD_GUIDE.md`。
4. 获得DOI后，将 `CODE_AVAILABILITY.txt` 中的占位符替换为正式链接。
