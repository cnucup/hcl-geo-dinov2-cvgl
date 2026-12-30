# Extending HCL-Geo to Vision Foundation Models for Limited-FoV Cross-View Geo-Localization

**Authors:** Cihat Nusret Uğurlu, Semih Güzel  
**Course:** CMP784 Deep Learning, Fall 2026 — Hacettepe University  

This repository extends the continual cross-view geo-localization framework **HCL-Geo** (*First Learn, Then Review*, AAAI 2026) from ConvNeXt-B to a shared Vision Transformer foundation model (**DINOv2 ViT-B/14**, `vit_base_patch14_dinov2.lvd142m`) on CVUSA and zero-shot CVACT across panoramic and narrow fields of view (`360_know`, `360°`, `270°`, `180°`, `90°`, `70°`).

---

## Pretrained Checkpoints & Colab Notebook

- **Experiment Notebook:** [`notebooks/cmp784_project.ipynb`](notebooks/cmp784_project.ipynb) *(end-to-end Google Colab runbook covering Stages I & II, diagnostics, gap probes, CVACT zero-shot transfer, and expert initialization controls)*
- **Trained Checkpoints & Saved Visuals (`HCL_Geo_runs/`):** **[Download from Google Drive (Viewer Access)](https://drive.google.com/drive/folders/1iJYvAywv92oEzu0iBVOoUTAr5sV4hSlH?usp=sharing)**

> **Note on legacy tags in diagnostic notebook cells:** Older diagnostic cells in the notebook use `S7` and `S8` as shorthand for **Stage II Full Fine-Tuning (LLRD)** and **Stage II Rank-16 LoRA**, respectively.

---

## Key Contributions & Headline Results (CVUSA, `seed=42`)

1. **Token-Grid Patch Distillation & ViT Experts:** Adapted Stage I shift-and-crop distillation to DINOv2's `10 × 54` ground patch-token grid (`~6.67°`/col vs. ConvNeXt's `15°`/col) and Stage II multi-FoV experts (`k=1` final transformer block + final norm) with optional attention `qkv`/`proj` LoRA (`r=16, α=32`).
2. **Stabilizing Continual ViT Training with LLRD (`γ = 0.7`):** Applying HCL-Geo's uniform CNN learning rate (`1e-4`) rewrites early ViT layers (`52.16%` Block 0 drift) and causes an `-11.02` pt Epoch-4 collapse in Stage II. Layer-wise learning-rate decay cuts Block 0 drift `25×` (`2.03%`) and closes `38%–61%` of the gap left by Stage II-only LLRD (`Run A`).
3. **Parameter-Efficient Stage II Review (LoRA):** Rank-16 LoRA matches Stage II Full FT across all six CVUSA settings (`79.88%` vs. `79.59%` Avg R@1) while updating `82.6×` fewer parameters (`1.39M / 123.4M = 1.13%` vs. `115.1M / 122.2M = 94.20%`) and shrinking checkpoints `~3×` (`~505 MB` vs. `~1.4 GB`).
4. **Controlled Gap Probes & Zero-Shot CVACT:** Tested `CLS ‖ Signed-GeM` pooling and `T4`-only untiled inputs (`--no_repeat_fov`) as narrow-FoV probes, plus zero-shot `CVUSA → CVACT` evaluation (`16.99%` Avg R@1 for DINOv2 LoRA vs. `15.42%` Full FT and `2.14%` ConvNeXt-B under horizon cropping `cut=264`).

| Method / Experiment | Ep | Trainable Params | `360_know` | `360°` | `270°` | `180°` | `90°` | `70°` | Avg R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Published HCL-Geo (ConvNeXt-B) | 40+80 | — | — | 97.6% | — | 92.4% | 75.2% | 68.3% | — |
| Old DINOv2 Stage I (`T4*`, Uniform LR) | 40 | 86.7M | 84.33% | 84.31% | 80.57% | 74.71% | 52.75% | 47.43% | 70.68% |
| Stage II `Run A` (LLRD on Old `T4*`) | 40 | 115.1M | 88.01% | 87.54% | 84.77% | 76.76% | 53.48% | 46.52% | 72.85% |
| New DINOv2 Stage I (`T4`, LLRD `0.7`) | 40 | 86.7M | 87.76% | 87.63% | 84.34% | 80.19% | 61.19% | 54.77% | 75.98% |
| **DINOv2 Stage II Full FT (LLRD `0.7`)** | 40 | 115.1M (94.2%) | **93.84%** | 93.56% | 90.89% | 83.30% | 61.91% | 54.04% | 79.59% |
| **DINOv2 Stage II LoRA (`r=16, α=32`)** | 40 | **1.39M (1.13%)** | 93.60% | **93.64%** | **91.02%** | **83.75%** | **62.36%** | **54.90%** | **79.88%** |

---

## Repository Layout

```text
├── notebooks/
│   └── cmp784_project.ipynb             # Full Colab notebook with sectioned Markdown headings
├── HCL_Geo/
│   ├── lora.py                          # LoRA linear wrapper for ViT qkv & proj layers
│   ├── loss.py                          # Symmetric InfoNCE + InfoNCE_class + distillation losses
│   ├── model.py                         # Base HCL-Geo model definitions
│   ├── model_contin_agg.py              # Stage I T4 with CLS || Signed-GeM aggregation
│   ├── model_expert_share_360_180_70.py # DINOv2 Stage I Teacher & Stage II 4-Expert / 3G1S models
│   ├── model_review_agg.py              # Stage II LoRA with CLS || Signed-GeM aggregation
│   ├── trainer.py / trainer_class.py    # Training loops (Stage I & Stage II)
│   ├── transforms.py / utils.py         # Data transforms (incl. Cut) & utilities
│   ├── dataset/                         # CVUSA dataloaders & --no_repeat_fov support
│   └── evaluate/                        # Recall@K & gallery similarity evaluation routines
├── train_cvusa_teacher.py               # Stage I T1 (360° North-aligned panoramic teacher)
├── train_cvusa_contin.py                # Stage I T2–T4 continual training (+ LLRD & --no_repeat_fov)
├── train_cvusa_review.py                # Stage II multi-expert Review training (Full FT / LoRA / LLRD)
├── train_cvusa_contin_agg.py            # Probe: Stage I T4 with CLS || Signed-GeM
├── train_cvusa_review_agg.py            # Probe: Stage II LoRA with CLS || Signed-GeM
├── evaluate_stage1_dinov2.py            # Stage I cross-FoV evaluation
├── evaluate_agg_halves_colab.py         # Probe: CLS vs. GeM vs. CLS||GeM & patch-norm outlier check
├── evaluate_cvact_zeroshot_colab.py     # Zero-shot CVUSA -> CVACT val evaluation
├── evaluate_ensemble_colab.py           # Optional score-level DINOv2 + ConvNeXt-B ensemble evaluation
├── visualize_appendix_qual_colab.py     # Appendix A two-page 70° qualitative retrieval grids
├── visualize_presentation_colab.py      # FoV-sweep & qualitative visual generators
├── visualize_top5_70fov.py              # Stage I Top-5 retrieval grid visualizer
├── make_presentation_charts.py          # Report & Appendix plots
├── make_tiling_probe_fig.py             # Appendix circular tiling probe figure
├── calc_distance_cvusa.py               # GPS hard-negative dictionary generator
└── train_*.sh                           # Shell runners for Stage I & Stage II experiments
```

---

## Checkpoint Directory Guide (Google Drive `HCL_Geo_runs/`)

| Drive Folder | Description |
| :--- | :--- |
| `cvusa_dinov2_stage1_llrd/` | Final LLRD Stage I checkpoints (`teacher/`, `360/`, `180/`, `70/`, plus `70_clsgem/` & `70_norepeat/`) |
| `cvusa_dinov2_stage2_review_from_llrd_fullft/` | Final Stage II Full FT with LLRD (`best_model.pth`, `weights_end.pth`) |
| `cvusa_dinov2_stage2_review_from_llrd_lora/` | Final Stage II Rank-16 LoRA (`best_model.pth`, `weights_end.pth`) |
| `cvusa_dinov2_stage2_lora_clsgem_20ep/` | Follow-up probe: Stage II LoRA + `CLS ‖ Signed-GeM` (20 epochs) |
| `cvusa_dinov2_stage2_review_from_llrd_*_t4init/` | Expert-initialization controls (all 4 experts initialized from `T4`) |
| `cvusa_dinov2_stage1/`, `cvusa_dinov2_stage2_*` | Earlier uniform-LR Stage I & diagnostic Stage II runs (`Run A`, `3G1S`, `k=2`, naive Full FT) |
| `presentation_visuals/` | Generated PDF/PNG plots and qualitative retrieval figures |

---

## Setup & Reproduction Commands

### 1. Environment
```bash
pip install -r requirements.txt
python calc_distance_cvusa.py   # Optional: generates cvusa_gps_dict.pkl for GPS hard-negative mining
```

### 2. Stage I (LLRD `γ = 0.7`, 40 epochs/task)
1. **Task $\mathcal{T}_1$ (`360_know` teacher):** `train_cvusa_teacher.py` (`--grad_checkpointing --lr 1e-4 --backbone_lr 1e-4 --layer_decay 0.7 --warmup_epochs 2`)
2. **Tasks $\mathcal{T}_2$ (`360°`) $\rightarrow$ $\mathcal{T}_3$ (`180°`) $\rightarrow$ $\mathcal{T}_4$ (`70°`):** `train_cvusa_contin.py` (`--layer_decay 0.7 --warmup_epochs 2`; $\mathcal{T}_4$ uses `--distill_weight 0.25 --ori_weight 0.10`)
   - See `train_stage1_dinov2.sh` and `notebooks/cmp784_project.ipynb` (Section 4) for exact CLI invocations.

### 3. Stage II Review (40 epochs, initialized from Stage I)
- **Full Fine-Tuning (`LLRD γ = 0.7`):**
  ```bash
  python -u ./train_cvusa_review.py \
    --mixed_precision --custom_sampling --gps_sample --sim_sample --normalize_features --cudnn_benchmark \
    --grad_checkpointing --model vit_base_patch14_dinov2.lvd142m --img_size 378 \
    --num_expert_blocks 1 --lr 1e-4 --backbone_lr 2e-5 --layer_decay 0.7 --warmup_epochs 2 \
    --epochs 40 --batch_size 128 --data_folder /content/dataset/cvusa \
    --continue_learn /path/to/cvusa_dinov2_stage1_llrd/70/best_model.pth
  ```
- **Rank-16 LoRA (`1.13%` trainable):** add `--use_lora --lora_r 16 --lora_alpha 32 --lr 1e-4 --warmup_epochs 2` (omit `--backbone_lr` / `--layer_decay`).

### 4. Gap Probes & Zero-Shot CVACT Evaluation
- **Stage I `T4` `CLS ‖ Signed-GeM` & Half-Descriptor Check:** `train_cvusa_contin_agg.py` + `evaluate_agg_halves_colab.py`
- **Stage I `T4` Untiled Crops:** `train_cvusa_contin.py ... --no_repeat_fov`
- **Zero-Shot `CVUSA → CVACT` Validation:** `evaluate_cvact_zeroshot_colab.py --ground_cutting 264`

---

## Acknowledgements
Built directly on top of the official [**HCL-Geo**](https://ojs.aaai.org/index.php/AAAI/article/view/37317) (Cheng et al., AAAI 2026) and **Sample4Geo** (Deuser et al., ICCV 2023) pipelines, using Meta AI's **DINOv2** (`vit_base_patch14_dinov2.lvd142m`) via `timm`.
