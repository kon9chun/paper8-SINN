# paper8-SINN

Superposition-Informed Neural Network (SINN) for parametric 2D steady-state heat transfer simulation.

## Repository Structure

```
paper8-SINN/
├── source_net/                     # SourceNet (HeatWbNet) — predicts homogeneous base field
│   ├── model_heatwb_best.pth       # Trained model weights (80 MB)
│   ├── train_heatwb_net.py         # Training script
│   ├── eval_heatwb.json            # Evaluation results
│   └── history_heatwb.npz          # Training history
│
├── boundary_net/                   # BoundaryNet v2 — predicts single-boundary perturbation
│   ├── model_best.pth              # Trained model weights (80 MB)
│   ├── train_boundary_net_v2.py    # Training script
│   ├── eval_result.json            # Evaluation results
│   └── history.npz                 # Training history
│
├── datasets/                       # Training datasets (Git LFS)
│   ├── dataset_heatwb.npz                        # SourceNet dataset (622 MB)
│   ├── dataset_boundary_reb.npz.part_aa          # BoundaryNet dataset part 1 (1.5 GB)
│   └── dataset_boundary_reb.npz.part_ab          # BoundaryNet dataset part 2 (581 MB)
│
├── ood_eval/                       # Out-of-domain evaluation results
│   ├── eval_sinn2_vs_direct_ood.json
│   └── sinn2_vs_direct_ood_per_sample.npz
│
├── unique_rectangles.npy           # Geometry parameter mapping
├── reassemble_dataset.sh           # Script to reassemble split dataset
└── README.md
```

## Dataset Note

`dataset_boundary_reb.npz` (2.1 GB) exceeds GitHub's LFS file size limit of 2 GB and is split into two parts. Run `reassemble_dataset.sh` to join them before training:

```bash
bash reassemble_dataset.sh
```

## Architecture

SINN decomposes the full temperature field via superposition:

$$T_{\text{SINN}} = 293.15 + \hat{T}_{\text{heatwb}} + \Delta\hat{T}_{\text{reb1}} + \Delta\hat{T}_{\text{reb2}}$$

- **SourceNet**: Encoder-Decoder + CoordConv, 10-dim input, predicts homogeneous base field
- **BoundaryNet**: Encoder-Decoder + CoordConv, 12-dim input, predicts single-boundary perturbation increment

## Key Results

| Model | Scenario | RMSE (mK) |
|-------|----------|:--------:|
| SourceNet | In-domain validation | 0.42 |
| BoundaryNet v2 | In-domain validation | 85.3 |
| SINN (full) | In-domain validation | ~2 |
| SINN2 (HeatWb+reb1) | OOD (b2 homogeneous) | 1.46 |
| DirectNet (baseline) | OOD (b2 homogeneous) | 1396 (R² < 0) |

## Citation

If you use this code or data, please cite the paper.