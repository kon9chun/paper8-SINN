# SINN: Decompose-and-Superpose for Steady-State Temperature Fields

Code and data for

> **Decompose-and-Superpose: A Superposition-Informed Neural Network for Steady-State
> Temperature Field Prediction**
> Chun Kong, Lance Zhao, Zhe Li
> *Applied Thermal Engineering* (under review)

The superposition-informed neural network (SINN) splits a steady-state conduction field into
one source-driven base subfield and one response subfield per controllable boundary,

```
T = T_source + dT_reb1 + dT_reb2
```

Each subfield is produced by a Fourier neural operator with five position features (FNO-5P), and
the field at any load state is recovered by analytical superposition. Because the networks see
only operator parameters and the single active channel, the supervision needed to cover the load
space grows as `K` (one basis field per channel) rather than as `n^K - 1` for an end-to-end map.

## Results

Subnetwork accuracy on the 3,040 validation conditions (RMSE, mK):

| Model | SourceNet | BoundaryNet |
|---|---|---|
| **FNO-5P (used by SINN)** | **0.220** | **0.999** |
| POD, 24 modes | 0.411 | 1.506 |
| CNN decoder | 0.744 | 2.129 |
| DeepONet | 2.840 | 22.371 |

Seven load states, RMSE (mK), from `dataset_direct.npz`:

| | S | R1 | R2 | S+R1 | S+R2 | R1+R2 | S+R1+R2 |
|---|---|---|---|---|---|---|---|
| SINN | 0.220 | 1.077 | 0.913 | 1.103 | 0.933 | 1.419 | 1.434 |
| End-to-end FNO-5P | 0.672 | 1.187 | 1.035 | 886 | 1253 | 1159 | 1932 |
| End-to-end CNN | 1.167 | 2.062 | 2.044 | 987 | 1259 | 1352 | 2063 |
| End-to-end POD | 1.134 | 1.696 | 1.602 | 954 | 942 | 1038 | 1908 |

The three end-to-end models are trained on S, R1 and R2 only; the last four columns are states
they never see. Inference on a single GPU: 5.55 ms per field for SINN (382x faster than the
COMSOL FEM solve, 2119 ms) and 2.75 ms per sample in batches of 256 (770x).

## Repository layout

```
.
├── datasets/
│   ├── dataset_heatwb.npz                     # SourceNet data (622 MB, Git LFS)
│   ├── dataset_boundary_reb.npz.part_aa       # BoundaryNet data, part 1 (1.5 GB, LFS)
│   ├── dataset_boundary_reb.npz.part_ab       # BoundaryNet data, part 2 (581 MB, LFS)
│   └── dataset_direct.npz                     # full-state data, 16-d input (800 MB, LFS)
├── src/
│   ├── common.py                  # paths, data loading, metrics
│   ├── fno_sinn.py                # FNO-5P subnets (SourceNet / BoundaryNet)
│   ├── subfield_baselines.py      # CNN / POD / DeepONet baselines on the subfields
│   ├── train_e2e3.py              # end-to-end FNO / CNN / POD
│   ├── build_align.py             # row-level alignment of the three datasets
│   ├── build_e2e3.py              # 16-d inputs and labels for the seven load states
│   ├── eval_subnets.py            # per-subfield metrics (helpers)
│   ├── eval_tag.py                # metrics for trained subnets; writes pred_FNO60_*.npy
│   ├── eval_e2e3.py               # seven-state evaluation of the end-to-end models
│   ├── export_preds.py            # exports baseline subfield predictions
│   ├── make_fig_data.py           # per-sample errors and the sample field for the figures
│   ├── make_figs.py               # Fig. 2 (ECDF) and Fig. 4 (error fields)
│   ├── make_fig_class.py          # Fig. 3 (RMSE per boundary-condition combination)
│   ├── make_fig_unseen.py         # Fig. 5 (unseen load state)
│   ├── make_table_states.py       # LaTeX body of the seven-state table
│   ├── bench_all.py               # latency benchmark (Table 12)
│   ├── bench_e2e.py               # latency of the end-to-end FNO-5P
│   ├── diag_fno.py                # where the FNO error sits
│   └── spectral_check.py          # energy captured by the 20x20 mode cut-off
├── simulation/
│   ├── build_heatwb_dataset.py    # COMSOL export -> dataset_heatwb.npz
│   ├── build_boundary_reb_dataset.py
│   ├── build_direct_dataset.py
│   └── unique_rectangles.npy      # 52 rectangles used in the sweep
├── reassemble_dataset.sh
├── requirements.txt
└── README.md
```

## Installation

Python 3.9+ and PyTorch 2.x. The results in the paper were produced with PyTorch 2.13 (CUDA 13.0)
on a single NVIDIA GPU; CPU execution works but is much slower.

```bash
git lfs install
git clone https://github.com/kon9chun/paper8-SINN.git
cd paper8-SINN
pip install -r requirements.txt
bash reassemble_dataset.sh      # joins the two BoundaryNet parts (2.1 GB)
```

`dataset_boundary_reb.npz` exceeds the 2 GB GitHub LFS limit and is stored in two parts; the
script concatenates them. Set `SINN_DATA=/path/to/datasets` if the data live elsewhere.

## Data

| File | Contents | Size |
|---|---|---|
| `dataset_heatwb.npz` | SourceNet: volumetric source, both boundaries homogeneous; 10-d input, field `T_source` | 651,467,366 B |
| `dataset_boundary_reb.npz` | BoundaryNet: no source, one active edge, both heating directions; 12-d input, field `dT_reb` | 2,181,557,159 B |
| `dataset_direct.npz` | Full state `S+R1+R2` simulated directly in COMSOL; 16-d input, 27,328 / 3,040 train/validation split | 800 MB |

Checksums (sha256, computed after `reassemble_dataset.sh`):

```
af014b315b0d3324c735b66b270a6bb8132f1d2cf4eeb0d18596c3c1f40723e6  dataset_heatwb.npz
c05d1a8a33588d9b319b0c7d46339092f79f3e126a9b14bd6b7dddcac258a867  dataset_boundary_reb.npz
5f130076b05b43516a89c217fe340cf76c12ca4a7de70d6249c72308faac8c6a  dataset_direct.npz
```

## Reproducing the paper

Run from the repository root. All artefacts are written to `cache/` and `results/`.

```bash
# 0. cache the 16-d parameter array, the fields, and the row alignment
python src/build_align.py

# 1. the two FNO-5P subnetworks (60 epochs, batch 48, cosine schedule, patience 15)
python src/fno_sinn.py --stage all --coord five --epochs 60 --tag f60 --patience 15
python src/eval_tag.py f60_          # -> results/metrics_subnets_f60.json, cache/pred_FNO60_*.npy

# 2. subfield baselines (Table 9)
for m in cnn pod deeponet; do
  python src/subfield_baselines.py --model $m --stage source   --epochs 60
  python src/subfield_baselines.py --model $m --stage boundary --epochs 60
done
python src/export_preds.py           # -> cache/pred_p26_*.npy

# 3. end-to-end models and the seven load states (Table 10)
python src/build_e2e3.py
python src/train_e2e3.py --arch fno --epochs 50
python src/train_e2e3.py --arch cnn --epochs 60
python src/train_e2e3.py --arch pod --epochs 60
for a in fno cnn pod; do python src/eval_e2e3.py --arch $a; done

# 4. figures
python src/make_fig_data.py
python src/make_figs.py            # Fig. 2 and Fig. 4
python src/make_fig_class.py       # Fig. 3
python src/make_fig_unseen.py      # Fig. 5

# 5. inference latency (Table 12)
python src/bench_all.py
python src/bench_e2e.py
```

The subnetwork checkpoints are written as `cache/f60_fno_sinn_source.pt` and
`cache/f60_fno_sinn_boundary.pt`; `eval_tag.py` reads the tag `f60_` and writes the metrics used in
Section 5.2. Training all models takes a few GPU-hours each; `--epochs` can be reduced for a quick
smoke test, at the cost of accuracy.

## Simulation data

`simulation/` contains the three scripts that converted the COMSOL exports into the `.npz` files
above, together with `unique_rectangles.npy` (the 52 rectangles of the sweep). They expect the
exported case directories next to them and are provided for reference; the assembled datasets are
the ones used in the paper.

## Citation

```bibtex
@article{kong2026sinn,
  title   = {Decompose-and-Superpose: A Superposition-Informed Neural Network for
             Steady-State Temperature Field Prediction},
  author  = {Kong, Chun and Zhao, Lance and Li, Zhe},
  journal = {Applied Thermal Engineering},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

Zhe Li, School of Vehicle and Mobility, Tsinghua University — zhe_li@tsinghua.edu.cn
