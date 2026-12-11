# NPP Sentinel AI | Nuclear Power Plant Fault Detection Using Machine Learning

**MENG-4040-0NA · Machine Learning · December 2026**  
**Team:** Mohammed Zaid Quadri · Ameer Imwafi · Ahmed Junaid  
**Instructor:** Professor Weijing Ma

> **Research prototype only.** These are **recorded PCTRAN simulations**, not operational nuclear-plant data. This repository is **not** a real reactor interface, an industrial alarm system, or a safety-certified application.

## Project at a glance

We compare three final machine-learning fault detectors—**Random Forest**, **XGBoost**, and a **PyTorch Autoencoder**—using **96 numerical nuclear plant simulator sensor measurements**. An **Isolation Forest** anomaly detector is also evaluated as an exploratory baseline in Notebook 02. The output is a **binary record-level classification:** `0 = NORMAL`, `1 = FAULT`.

Our central research question is whether these models classify simulated malfunctions correctly and how their performance changes when fault scenarios, sensor subsets, and preprocessing assumptions change.

The interactive **Streamlit dashboard** supports a simple simulator, recorded sensor trends, research metrics, a stress test, and a **five-stage Guided Demo**.

![Normal-operation dashboard](docs/screenshots/normal_operation.png)

## Verified research results

The revised dataset has **10,339 records** (609 normal, 9,730 fault-labelled) and **17 retained scenarios** (one normal plus 16 faults). There are **96 input sensors** per record; scenario names, time and labels are excluded from model inputs.

For the **selected scenario-disjoint advanced experiment**, the training/validation/test sizes were **6,449 / 1,945 / 1,945** records. Fault scenario IDs were split into train `03,04,06,09,10,11,12,15,17,20`, validation `07,18,19`, and test `01,02,16`. Normal measurements were split chronologically from **one normal run**.

| Final advanced model | Validation balanced accuracy | Held-out test balanced accuracy |
|:--|--:|--:|
| Random Forest (selected depth 2) | 72.16% | 89.88% |
| XGBoost (150 trees, depth 5, learning rate 0.03) | 94.67% | 100.00% |
| Autoencoder (96-feature reconstruction error) | 100.00% | 100.00% |

![Advanced validation and test comparison](results/advanced_model_comparison.png)

**Interpretation:** These numbers apply **only to a limited simulator dataset and this selected test split**; they are not estimates of reliability on real nuclear plants. Correlated time records and only one normal run limit the strength of independent evidence. In addition, the selected Autoencoder anomaly score was sensitive to five sensors: removing their positions **from the reconstruction-error scoring calculation**, without retraining the network, decreased validation balanced accuracy from **100.00% to 66.81%**.

Scenarios **05, 08, and 14** contained time-aligned sensor vectors indistinguishable from normal operation. They were omitted from the revised development dataset and are retained in the dashboard's **excluded-scenario stress test**. This demonstrates an *observability limit*, not a bug in the models.

![Model disagreement on held-out fault scenario 16](docs/screenshots/model_disagreement.png)

## Run the final dashboard

Keep `app.py`, `models/`, `prepared_data/`, and `results/` in the same repository root. All are included here, so the recorded dashboard can launch **without retraining**.

1. Install [Python 3.12](https://www.python.org/downloads/) and open a terminal in the repository root.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Launch the app:

   ```powershell
   python -m streamlit run app.py
   ```

4. Open the local URL printed in the terminal (usually `http://localhost:8501`). If the port is busy, use `python -m streamlit run app.py --server.port 8507`.

**Windows note:** If using the team's existing `C:\avacado\python.exe` interpreter, replace `python` in these commands with `"C:\avacado\python.exe"`. The dashboard loads saved Autoencoder weights on **CPU**, even when the experimental notebook supports **CUDA**.

> Only unpickle trained `.pkl` / `.joblib` artifacts from trusted sources. Serialized Python objects can execute code upon loading. Dependency-version changes can also affect model deserialization; use a compatible environment and verify predictions against the report.

### Interface

- **Simulator tab:** choose an offline recorded scenario and record; see the overall **2-of-3 majority summary**, three individual classifications, and a selected sensor trend. The majority is **not** a fourth trained model or a safety decision.
- **Explore mode:** manually inspect scenarios, reconstruction errors, XGBoost scores, time-series predictions and all 96 sensors through collapsible sections.
- **Guided Demo mode:** five steps—(1) normal operation, (2) loss-of-coolant fault, (3) model disagreement, (4) Autoencoder anomaly detection, and (5) research findings/limitations.
- **Research & Testing tab:** selected validation/test model comparison, scenario-specific results, sensor importance, study limitations and excluded-scenario stress examples.

**Interpretation details:** XGBoost's `predict_proba` output is not calibrated to the probability of a real nuclear accident. Autoencoder anomaly scores are transformed-space reconstruction MSE relative to a fixed training-derived threshold. Dashboard snapshots replay data; no live reactor monitoring occurs.

![LOCA fault detection](docs/screenshots/loss_of_coolant.png)

## Research notebooks (run in order)

All notebooks are in the **repository root**, because their file paths use `Path.cwd()` and they generate data/results relative to the working directory.

1. **`01_Dataset_Exploration_Documented.ipynb`** — inspect the original PCTRAN scenario spreadsheets, class imbalance, sensor behavior and initial identical rows; create `prepared_data/npp_prepared.csv`.
2. **`02_Model_Development_Documented.ipynb`** — preliminary Random Forest, XGBoost and Isolation Forest models, label/sensor contradictions, revised data, scenario-aware cross-validation, statistical testing and feature ablation. Creates `prepared_data/npp_revised.csv`.
3. **`03_Advanced_Model_Experiments_Documented_GPU.ipynb`** — scenario-disjoint fault evaluation, advanced tuning, signed-log + RobustScaler + clipping Autoencoder, CUDA-capable training, robustness analysis and saved figures/results.

### Reproducing the first notebook from raw data

The original PCTRAN data are published by [SFStefenon/NPPmalfunctions](https://github.com/SFStefenon/NPPmalfunctions). **Raw source spreadsheets are not redistributed in this project archive.** Follow the upstream repository's provenance and reuse terms.

Download/clone the original source into a directory beneath the project root, for example:

```text
repository-root/
└── source_data/
    └── NPPmalfunctions/
        └── Malfunctions/
            ├── 00 - Normal Operation/
            │   └── 0.xlsx
            └── ...
```

Notebook 01 recursively searches for a folder named `Malfunctions`. With the raw data present, open notebooks in the project root and **Restart Kernel → Run All**, in listed order. The generated prepared CSVs are already supplied for convenience and to run the dashboard offline.

**Important model preservation:** Notebook 03 has `EXPORT_VALIDATED_MODELS = False` by default. Rerunning CUDA experiments does **not** silently overwrite the saved, dashboard-approved model artifacts. Change that flag only after intentionally verifying and deciding to replace the official models.

### PyTorch and CUDA

Notebook 03 chooses `cuda` when supported, otherwise `cpu`. The team's development configuration used **PyTorch 2.5.1+cu118** and an **NVIDIA GeForce MX350**. For a different machine, use the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) if GPU support is needed. CPU-only installation is sufficient to launch the dashboard and generally to run this relatively small Autoencoder experiment. CUDA changes compute placement, not the scientific definition of the model.

## Repository structure

```text
.
├── README.md
├── app.py
├── requirements.txt
├── .gitignore
├── 01_Dataset_Exploration_Documented.ipynb
├── 02_Model_Development_Documented.ipynb
├── 03_Advanced_Model_Experiments_Documented_GPU.ipynb
├── prepared_data/
│   ├── npp_prepared.csv
│   └── npp_revised.csv
├── models/
│   ├── advanced_random_forest.pkl
│   ├── advanced_xgboost.pkl
│   ├── advanced_autoencoder.pth
│   ├── advanced_autoencoder_robust_scaler.pkl
│   ├── advanced_feature_names.pkl
│   ├── advanced_autoencoder_metadata.json
│   └── advanced_experiment_summary.json
├── results/                   # numerical tables, plots and experiment exports
├── scripts/                   # offline submission-file validation utility
└── docs/
    ├── NPP_Sentinel_AI_Final_Research_Report.pdf
    ├── NPP_Sentinel_AI_Final_Research_Report.docx
    └── screenshots/           # selected final dashboard evidence
```

## Scientific boundaries and limitations

- This is **record-level normal/fault classification**, not verified fault onset timing, event localization or a multi-class plant diagnostic system.
- The normal data came from **one** simulation; splitting its records cannot establish independence across operating conditions.
- Exact duplicate checking does not eliminate temporal dependence or changes in the plant state distribution.
- Some fault-labelled simulated runs have identical observed sensor data to normal runs; without additional information, no sensor-only classifier can infer the contradictory label.
- The Autoencoder network was trained using normal records; its **RobustScaler was fitted on the entire training partition**, so the full preprocessing pipeline is **not completely normal-only**.
- The Isolation Forest belongs to the **preliminary Notebook 02 experiments**, not the final dashboard model comparison.
- The final model scores should not be interpreted as plant-level reliability, validated incident probabilities or certification.

## Report, evidence and references

The complete academic submission is in [`docs/NPP_Sentinel_AI_Final_Research_Report.pdf`](docs/NPP_Sentinel_AI_Final_Research_Report.pdf) and an editable [Word version](docs/NPP_Sentinel_AI_Final_Research_Report.docx). It includes the literature review, methodological details, experimental tables, bias/ethics audit, 50 numbered figures and appendices.

**Primary data source:** [SFStefenon/NPPmalfunctions](https://github.com/SFStefenon/NPPmalfunctions). See the report's references for the additional peer-reviewed research and method citations.

**Security and academic scope:** This project uses simulated educational data and locally loaded serialized model files. Do not connect it to an operational nuclear system or use it as a safety instrument.
