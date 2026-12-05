# TDSign

Official PyTorch implementation of the manuscript:

> **TDSign: Adaptive Enhancement of Fine-Grained Temporal Details for Continuous Sign Language Recognition**  
> Weihuang Yu, Guangqian Kong, and Xun Duan  
> College of Computer Science and Technology, Guizhou University

TDSign captures fine-grained temporal details that can be overlooked within holistic sign motion. It contains two complementary components:

## Results

Word error rate (WER, %) on three CSLR benchmarks. Lower is better. TDSign uses RGB input only.

| Method | PHOENIX14 Dev | PHOENIX14 Test | PHOENIX14-T Dev | PHOENIX14-T Test | CSL-Daily Dev | CSL-Daily Test |
|---|---:|---:|---:|---:|---:|---:|
| TDSign | **16.8** | **16.9** | **16.4** | **17.8** | **25.0** | **24.1** |

## Ablation Studies
Ablation experiments are conducted on the PHOENIX14 dataset to verify the effectiveness of ATDE and DSTS. Word error rate (WER, %) is reported, lower is better.

| Setting | PHOENIX14 Dev | PHOENIX14 Test |
|---|---:|---:|
| Baseline | 18.9 | 18.9 |
| w/ ATDE only | 17.4 | 17.6 |
| w/ DSTS only | 18.2 | 18.4 |
| w/ ATDE + DSTS (TDSign) | **16.8** | **16.9** |

### Robustness and Stage Deployment Ablation
To demonstrate the robustness of our model, we report the mean ± std of WER (%) over multiple runs with different random seeds on PHOENIX-2014. 

| Stage 2 | Stage 3 | Stage 4 | Dev (%) ↓ | Test (%) ↓ |
| :---: | :---: | :---: | :---: | :---: |
| ✓ | – | – | 17.18 ± 0.03 | 18.15 ± 0.06 |
| – | ✓ | – | 17.26 ± 0.01 | 17.67 ± 0.14 |
| – | – | ✓ | 17.22 ± 0.05 | 18.02 ± 0.09 |
| ✓ | ✓ | – | 17.02 ± 0.03 | 17.68 ± 0.23 |
| ✓ | – | ✓ | 17.50 ± 0.12 | 17.91 ± 0.39 |
| – | ✓ | ✓ | 17.16 ± 0.06 | 17.58 ± 0.07 |
| ✓ | ✓ | ✓ | **16.86 ± 0.03** | **17.14 ± 0.23** |

*Note: The full deployment (Stages 2, 3, and 4) achieves the best and most stable performance. The minimal standard deviation (e.g., ±0.03 on Dev) proves that the improvements are not due to run-to-run variance.*

### Comparison with Temporal-Detail Mechanisms
To evaluate the architectural superiority and parameter efficiency of our proposed ATDE (referred to as FTDE in earlier versions), we compare it with other temporal-detail mechanisms on PHOENIX-2014. All variants maintain a similar parameter budget (~69.70M) to ensure a fair comparison.

| Method | Params (M) | Dev (%) ↓ | Test (%) ↓ |
| :--- | :---: | :---: | :---: |
| Baseline | 68.28 | 18.90 ± 0.10 | 18.91 ± 0.06 |
| TDN-style  | 69.70 | 17.73 ± 0.06 | 17.97 ± 0.10 |
| TEA-ME-style  | 69.70 | 18.17 ± 0.06 | 18.33 ± 0.06 |
| T-Res + SE-C  | 69.70 | 17.83 ± 0.06 | 17.87 ± 0.06 |
| **ATDE (Ours)** | **69.70** | **17.53 ± 0.05** | **17.63 ± 0.09** |

### Inference Cost and Speed

We evaluate the computational cost and inference speed of our modules on a single NVIDIA L20 GPU with a batch size of 2. All speeds are measured in Clips/s.

| Method | Test WER (%) ↓ | Params (M) | GFLOPs | Speed (Clips/s) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (R34) | 18.93 ± 0.06 | 68.28 | 472.03 | 15.72 ± 0.09 |
| + ATDE (Ours) | 17.63 ± 0.09 | 69.70 | 473.20 | 14.89 ± 0.01 |
| + DSTS (Ours) | 18.63 ± 0.23 | 68.28 | 472.03 | 15.72 ± 0.09 |
| **TDSign (Full)** | **17.14 ± 0.23** | **69.70** | **473.20** | **14.89 ± 0.01** |

**Notes:**
- **ATDE** introduces only a minimal overhead of **+1.42M parameters** (+2.1%) and **+1.17 GFLOPs** (+0.25%) over the baseline, while achieving a significant WER improvement. The slight drop in inference speed (from 15.72 to 14.89 Clips/s) is highly acceptable given the accuracy-efficiency trade-off.
- **DSTS** is a training-only auxiliary module. As shown in the table, it incurs **zero** additional inference cost (identical Params, GFLOPs, and Speed as the Baseline).

*Note: Our ATDE introduces only a minimal parameter increase (~1.42M) over the baseline and significantly outperforms other temporal-detail mechanisms under the same parameter budget.*

## Visualization and Analysis

To provide deeper insights into how TDSign captures fine-grained temporal details, we provide comprehensive qualitative and quantitative visualizations. 

### 1. Comprehensive Grad-CAM Comparison
<div align="center">
  <img src="./fig7.png" width="100%">
</div>

A comprehensive Grad-CAM comparison across 10 consecutive frames and 5 state-of-the-art methods. While the Baseline and SEN exhibit scattered attention (e.g., drifting to the background or body), and CorrNet+ occasionally fails to maintain focus, our **FDSign** consistently and precisely focuses on highly informative fine-grained regions (hands and face). This demonstrates that our ATDE effectively guides the visual backbone to capture subtle temporal details.

### 2. Word Discrimination and Band-specific Temporal Allocation
![Word Discrimination and Grad-CAM](./1.png)
**Top:** Grad-CAM comparison between CorrNet+ and TDSign across different frames (f128, f135). TDSign produces more focused attention on fine-grained regions (hands/face).  
**Bottom-Left:** Band-specific temporal allocation showing dynamic energy distribution across different frequency bands.  
**Bottom-Right:** CTC log-likelihood ratio for word discrimination. The adaptive gain mechanism significantly improves the model's ability to distinguish confused gloss pairs compared to fixed gain and baseline models.

### 3. Spectral Profiles of Residual Operators
![Spectral Profiles](./2.png)
**(a) Residual operators:** The multi-scale temporal residuals \(D_1, D_2, D_3\) act as band-pass filters, capturing different frequency components of temporal motion.  
**(b) Temporal activity:** Residual RMS over the original frame index.  
**(c) Spectral profiles:** Unit-integral PSD showing the distinct frequency distributions captured by each band, proving that our method extracts structured, brief changes rather than simply smoothing.

### 4. Error Correction via CTC Decoding
![CTC Decoding Comparison](./3.png)
A sequence-level comparison of CTC decoding results. Compared to the Baseline and other methods, TDSign (FDSign) effectively corrects substitution and insertion errors (e.g., the word `BESONDERS`), reducing the sentence-level WER from 50.00% to 25.0%.

### 5. Adaptive Gain Adjustment
![Adaptive Gain Adjustment](./4.png)
**(a) Spatial amplitude adjustment:** The modulated residual highlights specific hand/face regions instead of uniformly scaling the whole image.  
**(b) Temporal gain:** The effective RMS gain dynamically fluctuates across frames.  
**(c) Spatial reweighting:** The spatial energy TV (Total Variation) demonstrates that our method performs non-uniform, spatially adaptive reweighting of fine-grained details.

## Prerequisites

- Python 3.8
- PyTorch
- `ctcdecode` for beam-search decoding
- `sclite` (optional) for detailed evaluation statistics

## Implementation

The main components are located in：

- `modules/resnet.py`: ResNet34 visual backbone and ATDE;
- `slr_network.py`: DSTS, sequence modeling, and auxiliary CTC supervision.

ATDE is inserted after Stages 2, 3, and 4 of the visual backbone. DSTS contains Detail-aware Weighted Aggregation (DWA) and Temporal Detail Modeling (TDM), shares its temporal module across stages, and reuses the classifier of the main recognition path.

The full model uses `type=2`. The other settings are provided for reproducing the ATDE gain ablation:

| `type` | Learned Gain | Reliability | Setting |
|---:|:---:|:---:|---|
| `0` | - | - | Equal-weight residual aggregation |
| `1` | Yes | - | Gain estimation without reliability cues |
| `2` | Yes | Yes | Full ATDE |
| `3` | - | Yes | Direct reliability weighting |

## Data Preparation

TDSign is evaluated on:

- [RWTH-PHOENIX-Weather 2014](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX/)
- [RWTH-PHOENIX-Weather 2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/)
- [CSL-Daily](https://ustc-slr.github.io/datasets/2021_csl_daily/)

Please request or download each dataset from its official provider and follow its license. The datasets are not redistributed in this repository.

The expected directory structure is:

```text
dataset/
├── phoenix2014/
│   └── phoenix-2014-multisigner/
│       └── features/
│           └── fullFrame-256x256px/
├── phoenix2014-T/
│   └── features/
│       └── fullFrame-256x256px/
└── CSL-Daily/
    └── sentence/
        └── frames_256x256/
```

Symbolic links can be used instead of copying the datasets:

```bash
mkdir -p dataset/phoenix2014
ln -s /path/to/phoenix-2014-multisigner dataset/phoenix2014/phoenix-2014-multisigner
ln -s /path/to/PHOENIX-2014-T dataset/phoenix2014-T
ln -s /path/to/CSL-Daily dataset/CSL-Daily
```

Generate the resized frames and annotation metadata with the preprocessing scripts supplied in `preprocess/`:

```bash
cd preprocess

# PHOENIX-2014
python dataset_preprocess.py --process-image --multiprocessing

# PHOENIX-2014T
python dataset_preprocess-T.py --process-image --multiprocessing

# CSL-Daily
python dataset_preprocess-CSL-Daily.py --process-image --multiprocessing
```

## Training

Select the target dataset in the configuration or pass it from the command line. For example:

```bash
# PHOENIX-2014
python main.py --device 0 --dataset phoenix2014 \
  --work-dir ./work_dir/phoenix2014/

# PHOENIX-2014T
python main.py --device 0 --dataset phoenix2014-T \
  --work-dir ./work_dir/phoenix2014-T/

# CSL-Daily
python main.py --device 0 --dataset CSL-Daily \
  --work-dir ./work_dir/CSL-Daily/
```

The experiments reported in the paper use:

- an ImageNet-pretrained ResNet34 backbone;
- the TLP temporal encoder followed by a two-layer BiLSTM with hidden dimension 1,024;
- Adam with an initial learning rate of `1e-4` and weight decay of `1e-4`;
- a batch size of 2 and 80 training epochs;
- learning-rate decay by a factor of 0.2 at epochs 40 and 60;
- `224 x 224` RGB crops;
- one NVIDIA L20 GPU.

## Evaluation

To evaluate a model trained with this repository, run:

```bash
python main.py --device 0 --dataset phoenix2014 --phase test \
  --load-weights /path/to/trained_model.pt \
  --work-dir ./work_dir/phoenix2014_test/
```

Replace `phoenix2014` with `phoenix2014-T` or `CSL-Daily` for the other datasets.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{yu2026tdsign,
  title  = {TDSign: Adaptive Enhancement of Fine-Grained Temporal Details for Continuous Sign Language Recognition},
  author = {Yu, Weihuang and Kong, Guangqian and Duan, Xun},
  year   = {2026}
}
```

The citation will be updated after publication.

## Acknowledgments

This codebase builds upon [VAC](https://github.com/VIPL-SLP/VAC_CSLR), [CorrNet](https://github.com/hulianyuyy/CorrNet), and [SlowFastSign](https://github.com/kaistmm/SlowFastSign). We thank the authors for releasing their code.

This work was supported by the Guizhou Provincial Basic Research Program (Natural Science) under Grant No. Qiankehe Foundation MS[2026]081.
