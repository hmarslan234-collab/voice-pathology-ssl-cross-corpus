# Cross-corpus voice pathology detection with frozen speech foundation models

Code, result tables and figures for the manuscript *Cross-Corpus Generalization of Speech Foundation Models for Voice Pathology Detection: A Speaker-Independent, Age-Controlled, Multi-Database Evaluation* (Journal of Voice, submitted).

## What is here

| Folder | Content |
|---|---|
| `results/` | All result tables used in the manuscript (leave-one-corpus-out summaries and bootstrap results, within-corpus probes, corpus-identity probe, naive versus matched comparison, severity analysis, participant and count tables, standardization statistics, environment). `loco_scores_*.npz` hold per-recording scores. |
| `figures/` | Figures 1 to 5 and Supplementary Figure S1 (PNG, 600 dpi; PDF for Figures 2 to 5 and S1). |
| `scripts/` | `fig1_framework.py` (isometric 3D framework figure), `make_result_figures.py` (Figures 2 to 5, S1 from `results/`), `build_manuscript.py` (reads `results/` and fills the manuscript numbers). |
| `notebooks/` | `JVoice3_pipeline.ipynb`: the Colab pipeline (standardization, matching, feature extraction, evaluation), with outputs. |
| `logs/`, `config.json` | Run logs and configuration (seed 42, 16 kHz, vowel /a/, three encoders). |

## Data (not redistributed)

* **SVD**, Saarbruecken Voice Database: https://stimmdb.coli.uni-saarland.de/
* **VOICED**, PhysioNet: https://physionet.org/ (search "VOICED database")
* **PVQD**, Mendeley Data, doi:10.17632/9dz247gnyb.4 (CC BY 4.0)

Download each database under its own terms and point the notebook to the local copy. Pretrained encoders are downloaded automatically from the Hugging Face hub: `facebook/wav2vec2-base`, `facebook/hubert-base-ls960`, `microsoft/wavlm-base`.

## Reproducing the tables and figures

```
pip install -r requirements.txt
python scripts/make_result_figures.py results figures      # Figures 2-5, S1
python scripts/fig1_framework.py                           # Figure 1 (edit paths at top if needed)
```

## Pipeline notebook

`notebooks/JVoice3_pipeline.ipynb` was run in Google Colab and saves each step to Google Drive (paths start with `/content/drive/MyDrive/`; edit them to your own folders). Run the cells in order; the VOICED download uses the open PhysioNet bucket.

## Environment

Python 3.13, torch 2.14, transformers 5.24, scikit-learn 1.6, numpy 2.4, pandas 2.2, scipy 1.16, librosa 0.11, praat-parselmouth 0.4.7. Embeddings were extracted on an NVIDIA T4 GPU. Seed 42 throughout.

## Citation

Please cite the manuscript once published. Replace this line with the final reference and DOI.
