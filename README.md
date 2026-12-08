<p align="center">
  <img src="docs/media/banner.png" alt="Finding the stars that erupt in millions of crowdsourced observations" width="100%">
</p>

<h1 align="center">Cosmic Event Crowdsourcing Platform</h1>

<p align="center">
  <b>Detecting anomalous variable stars in crowdsourced observations, by learning which observers to trust.</b>
</p>

<p align="center">
  <img alt="Conference" src="https://img.shields.io/badge/ICABDAI%202026-abstract%20accepted-8a5cf6?style=for-the-badge">
  <img alt="Status" src="https://img.shields.io/badge/paper-in%20publication-f4b860?style=for-the-badge">
</p>

<p align="center">
  <img alt="Hadoop" src="https://img.shields.io/badge/Hadoop-HDFS%20%C2%B7%20YARN-66ccff?logo=apachehadoop&logoColor=white">
  <img alt="Spark" src="https://img.shields.io/badge/Apache%20Spark-3.5-e25a1c?logo=apachespark&logoColor=white">
  <img alt="Hive" src="https://img.shields.io/badge/Apache%20Hive-3.1-fdee21?logo=apachehive&logoColor=black">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-RGA--Net-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white">
  <img alt="Tableau" src="https://img.shields.io/badge/Tableau-dashboards-e97627?logo=tableau&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-web%20app-ff4b4b?logo=streamlit&logoColor=white">
</p>

> [!NOTE]
> **The abstract has been accepted at the International Conference on Advances in Biosciences, Data Science and AI
> (ICABDAI 2026), Paper ID 537. The full paper is in the publication process.**

---

## ✨ At a glance

| | |
|---|---|
| 🌌 **Data** | 637,966 crowdsourced **AAVSO** observations (60 stars, 877 observers) + **8.53 GB of ZTF DR24** survey light curves (117 files, 4.1 M light curves, **841 M measurements**, ~1,300× more than AAVSO) |
| ⚙️ **Big Data pipeline** | HDFS + YARN + Spark SQL + Hive clean 841 M measurements in one pass. **92.3 %** of the ZTF data is kept (**7.61 GB**, 152 % of the 5 GB target), and AAVSO is filtered to 188,914 high-quality observations |
| 👥 **Observer reliability A_k** | Every observer is scored against the consensus of the others, then **independently validated against ZTF**: Spearman ρ = −0.311 (p = 0.0053, 79 observers) |
| 🧠 **RGA-Net** | A Transformer whose attention is gated by observer reliability, pre-trained on 25,309 ZTF windows and fine-tuned on AAVSO; inference is distributed with Spark |
| 🏆 **Result** | **MCC 0.630 vs 0.471** for the best prior approach (+34 %), ahead on **9 of 10** star-grouped splits |

## 📊 Results

Test set, mean over **10 star-grouped splits** (no star appears in more than one of train, validation and test). The
decision threshold is chosen on validation; the test set is used once.

| Model | MCC | ROC-AUC | AUPRC | Cohen's κ | Brier ↓ |
|---|---|---|---|---|---|
| **RGA-Net (proposed)** | **0.630 ± 0.139** | **0.886** | **0.896** | **0.604** | **0.153** |
| Random Forest (best prior approach) | 0.471 ± 0.156 | 0.810 | 0.837 | 0.427 | 0.182 |
| Decision Tree | 0.333 ± 0.183 | 0.730 | 0.736 | 0.300 | 0.307 |
| Gaussian Naive Bayes | 0.271 ± 0.190 | 0.633 | 0.666 | 0.241 | 0.363 |
| Logistic Regression | 0.190 ± 0.273 | 0.664 | 0.702 | 0.170 | 0.280 |

- **+34 % MCC**, **+41 % κ**, **+9 % ROC-AUC**, **+7 % AUPRC** and a **16 % lower Brier score** than the best prior approach.
- RGA-Net beats Random Forest on **90 %** of splits and Naive Bayes, Decision Tree and Logistic Regression on **100 %**.
- **Observer reliability is what matters:** removing it (observer-blind variant) lowers MCC by **22 %**; adding the
  observer features to classic models raises Logistic Regression by **+177 %** and Random Forest by **+24 %** MCC.

<p align="center">
  <img src="docs/media/results.png" alt="Results scene from the demo video" width="49%">
  <img src="docs/media/reliability.png" alt="Observer reliability scene from the demo video" width="49%">
</p>

## 🎬 Demo

- **Demo video (2 min):** [docs/media/cosmic_demo.mp4](docs/media/cosmic_demo.mp4)
- **Interactive web dashboard:** [webapp/](webapp/) (Streamlit). It has 4 tabs: an Overview (cleaning Sankey, sky
  chart), Models (radar, dumbbell, per-split box plots, ablation violins), a Star explorer (light curve coloured by
  A_k, per-window prediction heatmap) and Observers.
  ```bash
  cd webapp && pip install -r requirements.txt && streamlit run app.py
  ```
  On Windows, double-click `webapp/run_dashboard.bat`.
- **Tableau dashboards:** a bubble matrix, ablation bubbles, prediction heatmap, treemap of observers and packed
  bubbles of the cleaning steps, built from the pipeline's `dashboard_data` tables.

## 🏗️ Architecture

<p align="center"><img src="docs/figures/architecture.png" alt="Architecture" width="90%"></p>

| Phase / step | What | Tool |
|---|---|---|
| 1 `ztf_select`, `ztf_download`, `ztf_audit` | 117 ZTF DR24 light-curve files (8.53 GB), MD5-verified, never downloaded twice | Python |
| 0 `audit` | AAVSO dataset audit | Python |
| 2 `ingest`, `preprocess`, `score`, `features` | AAVSO → HDFS → partitioned Hive; Spark SQL cleaning; observer reliability A_k | HDFS, Spark, Hive |
| 2 `ztf_ingest`, `ztf_clean`, `ztf_label` | ZTF → HDFS → Hive (field × filter); one-pass array cleaning; VSX labels (2″); AAVSO overlaps excluded | HDFS, Spark SQL, Hive |
| 2 `windows`, `ztf_windows`, `akval` | 100-day windows and token sequences; 10 star-grouped splits; A_k checked against ZTF | Spark |
| 3 `classify` | Naive Bayes, Decision Tree, Random Forest, Logistic Regression, with and without observer features | Spark MLlib |
| 3 `rganet` | ZTF pre-training, validation grid per split, 4 variants × 10 seeds, resumable | PyTorch (GPU) |
| 3 `infer`, `compare` | Spark scores every window; MCC, ROC-AUC, AUPRC, κ, Brier; paired Wilcoxon tests | Spark, SciPy |
| 4 `dashboard`, `report` | Dashboard tables, figures with generated captions, `DATA_FLOW.txt` | Spark, Plotly |

## 🚀 Run it

1. Open the notebook in Colab with a **T4 GPU**:
   <https://colab.research.google.com/github/lowkey2556/cosmic-events/blob/main/notebooks/cosmic_colab.ipynb>
2. Run the cells in order (full guide with timings: **[docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md)**). The last section,
   **▶️ RESULTS — start here**, only reads saved files and ends with `ALL RESULTS SHOWN`.

<details>
<summary><b>Running steps yourself, configuration and tests</b></summary>

```bash
python run.py audit --data real                       # any single step
python run.py preprocess+windows --data real          # several steps in one Spark session
python run.py all --data real                         # the whole pipeline (not the downloads, not scalability)
python run.py windows --set windows.length_days=80    # any setting can be overridden
bash scripts/local_e2e.sh                             # whole chain on synthetic data, Spark local mode
python -m pytest -q tests                             # unit tests (synthetic data only)
```

All parameters live in [config/settings.yaml](config/settings.yaml). Every path comes from one setting,
`PROJECT_ROOT` (`MyDrive/cosmic_roja`): AAVSO CSVs go in `data/`, and everything the pipeline writes goes under
`v3_5GB/`. Synthetic data is for building and testing only and never touches the real outputs.

After a Colab reset, Drive keeps the cache, models, predictions and outputs: run SETUP and the stack cells again,
and finished work is reused.
</details>

## 📁 Repository layout

```
config/       settings.yaml, label_map.yaml, style.yaml
setup/        install, start, stop and smoke-test scripts for Hadoop, YARN, Spark and Hive
src/cosmic/   ingest, preprocess, observer_score, ztf_spark, windows, classify, rganet, infer,
              evaluation, compare, plots (Plotly), report, dashboard, ...
notebooks/    cosmic_colab.ipynb (generated by scripts/build_notebook.py)
webapp/       Streamlit dashboard + its data tables
docs/         COLAB_GUIDE, PROPOSED_MODEL, CLASSIFICATION, PREPROCESSING, DATA_FLOW_EXPLAINED, media/
tests/        pytest unit tests
```

**Docs:** [PROPOSED_MODEL](docs/PROPOSED_MODEL.md) · [CLASSIFICATION](docs/CLASSIFICATION.md) ·
[PREPROCESSING](docs/PREPROCESSING.md) · [DATA_FLOW_EXPLAINED](docs/DATA_FLOW_EXPLAINED.md) ·
[DATA_DOWNLOAD](docs/DATA_DOWNLOAD.md) · [INSTALL](docs/INSTALL.md) · [COLAB_GUIDE](docs/COLAB_GUIDE.md)

<p align="center"><sub>Data: AAVSO International Database · ZTF DR24 (NASA/IPAC IRSA) · VSX. All graphs are made with Plotly; the diagram with Graphviz.</sub></p>
