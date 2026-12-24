# Kepler Signal Atlas

**How much can a few transit measurements tell us about a Kepler object's catalog disposition?**

Using period, depth, duration and impact parameter, a boosted tree model achieves **0.932 ROC-AUC** on stars held out from training. Adding six planet and stellar properties raises that to **0.950**. The larger model makes 221 fewer classification errors at a 0.50 cutoff.

[Open the source for the explorer](atlas.html) · [Training and evaluation](benchmark.js) · [Full results by fold](benchmark.json) · [Kepler data](Dataset/cumulative_2025.10.04_01.30.34.csv)

## Try it locally

Download the repository ZIP and extract it, or clone this branch.

```sh
git clone -b kepler-atlas https://github.com/daud-shahbaz/exoplanet-ai.git
cd exoplanet-ai
```

Open **atlas.html** in a desktop browser and select **Dataset/cumulative_2025.10.04_01.30.34.csv**. Keep benchmark.js beside the HTML. The tab may pause while training. No server, account, Python installation or external API is needed.

- Move the cutoff from 0.50 to 0.90. Watch how quickly confirmed planets disappear from the review list.
- Search for **K01856.01**. The snapshot lists this 46.30-day signal as a candidate. It scores 0.956 with all ten inputs versus 0.887 with the transit inputs alone. Its status may have changed since the snapshot.
- Switch to false alarms or missed planets to inspect mistakes. Export the filtered rows as CSV.

For a reproducible command-line run with Node.js 20+ and no packages, run from the repository root.

```sh
node benchmark.js            # print metrics
node benchmark.js --check    # compare with benchmark.json and run sanity checks
node benchmark.js --export   # write all 9,564 scores to kepler-scores.csv
```

## What the experiment measures

The [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) cumulative Kepler table dated October 4, 2025 contains **9,564 objects around 8,214 stars**. We predict the archive's disposition from tabular measurements. We do not search raw telescope light curves.

| Disposition | Objects | Role |
|---|---:|---|
| Confirmed | 2,746 | Positive |
| False positive | 4,839 | Negative |
| Candidate | 1,979 | Scored separately, excluded from fitting and metrics |

Each object receives one prediction from a model that never saw its host. Five folds use `kepid % 5`. Each fit learns medians and quantile boundaries from the other four folds. Host IDs, catalog names, disposition scores and vetting flags are excluded from inputs.

All three experiments use the same implementation of logistic gradient boosting with 60 trees, maximum depth 3, 32 bins, minimum leaf size 20, learning rate 0.12 and L2 penalty 2. Results pool 7,585 out-of-fold predictions. Classification metrics use a 0.50 cutoff.

| Inputs | Accuracy | Precision | Recall | ROC-AUC | Brier loss ↓ |
|---|---:|---:|---:|---:|---:|
| Estimated planet radius | 73.95% | 62.70% | 69.23% | 0.8191 | 0.1631 |
| Period, depth, duration, impact | 85.84% | 76.88% | 87.07% | 0.9324 | 0.1021 |
| All ten | **88.75%** | **81.94%** | **88.42%** | **0.9501** | **0.0867** |

The full model adds estimated planet radius, equilibrium temperature, insolation, stellar temperature, surface gravity and stellar radius to the four transit inputs. At 0.50 it avoids 184 false alarms and recovers 37 additional confirmed planets relative to the transit model. ROC-AUC ranges from 0.946 to 0.958 across folds.

### How strict should review be?

| Cutoff | Confirmed recovered | False alarms | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 0.50 | 2,428 | 535 | 318 | 81.94% | 88.42% |
| 0.80 | 1,233 | 74 | 1,513 | 94.34% | 44.90% |
| 0.90 | 136 | 5 | 2,610 | 96.45% | 4.95% |

Only nine unresolved objects clear 0.90. Their true precision is unknown. Scores measure resemblance to the resolved sample and are uncalibrated. Follow-up selection, derived catalog inputs and differences between missions limit interpretation. These results cannot confirm individual planets or establish performance on TESS or K2.

**Missing data check.** Depth is missing for 363 objects and insolation for 321. Among the 259 resolved rows missing at least one input, 257 are false positives. Restricting evaluation to the 7,326 complete rows without retraining gives 88.38% accuracy and 0.9489 ROC-AUC. Missing measurements may themselves reveal how objects were vetted.

## Original Space Apps work

The [TensorFlow trainer](train_models.py) contains DNN, 1D CNN and LSTM definitions. The revised script reads the bundled CSV, excludes candidates and uses separate host folds for training (2–4), validation (1) and testing (0). CNN and LSTM here operate on ordered table columns, with no time-series interpretation. These optional models have not been re-benchmarked. The earlier 82.49% ensemble result used a different target and split and is not comparable.

To try the optional neural experiment in a fresh Python environment, run `python -m pip install -r requirements.txt` then `python train_models.py` from the root. Training writes local weights, a scaler and metadata under models/ and replaces the historical metadata there. The original Flask prototype, comparison scripts and historical outputs are separate from the atlas. Trained neural weights are excluded by .gitignore.

**NASA Space Apps Challenge 2025 team**  
Daud Shahbaz (Team Lead) · Abdul Muizz (Strategy Lead) · Aswad Sheeraz (AI Lead) · Sameed Irfan (Web Lead) · Abiha Azhar (Documentation Lead) · Maheen Sajid (Demo Lead)
