# Exoplanet AI

Explore **19,073 catalog entries** from Kepler, TESS and K2. Click a signal to inspect its measurements, search by host, or compare classifiers trained with and without derived transit features.

## Run locally

With Python 3.10+ and Node.js 20+ installed, no extra packages are needed for Exoplanet AI.

```sh
git clone -b kepler-atlas https://github.com/daud-shahbaz/exoplanet-ai.git
cd exoplanet-ai
python build.py
```

Open **index.html** after the build. [build.py](build.py) reads the three raw October 2025 CSVs in [Dataset](Dataset), then [study.js](study.js) trains the models and writes catalog.js and [study.json](study.json). The large generated catalog stays local. The older atlas.html and benchmark.json cover the original Kepler baseline only. Run `node benchmark.js --check` to verify that baseline.

## Does feature engineering help?

The comparison uses the same stars, folds, boosted tree settings and 0.50 decision threshold for each pair. Metrics pool held-out predictions within each mission.

| Mission | Inputs | Accuracy | ROC-AUC | False alarms | Missed positives |
|---|---|---:|---:|---:|---:|
| Kepler | 10 baseline | 88.75% | 0.9501 | 535 | 318 |
| Kepler | 14 total | **90.05%** | **0.9617** | 499 | 256 |
| TESS | 9 baseline | 81.62% | 0.8875 | 337 | 134 |
| TESS | 13 total | **83.02%** | **0.9017** | 276 | 159 |

Kepler makes 98 fewer errors. TESS trades 25 more missed positives for 61 fewer false alarms. Use **Models** to vary the cutoff. Candidate scores are uncalibrated rankings. They cannot establish a discovery.

### Data and evaluation

- **Kepler** · 9,564 entries. Confirmed vs false positive, with 1,979 candidates held out of fitting and metrics.
- **TESS** · 7,703 entries. Group CP and KP as positives, FP and FA as negatives. Score PC and APC separately from evaluation (5,141 entries). The UI groups false alarms with false positives and shows the original status on selection.
- **K2** · 1,806 unique default objects from 4,004 measurement rows. Radius is available for 569/580 confirmed objects but only 43/242 false positives. Exoplanet AI shows measurements without fitting a classifier. Refuted records retain a separate category.
- Counts are mission entries. We do not cross-match hosts across missions or count standardized copies again.

Each mission model uses five host-grouped folds (Kepler ID or TIC ID modulo five). The [tree implementation](benchmark.js) learns 32-bin quantiles and median replacements from training stars only. Each fit uses 60 logistic boosting rounds, depth 3, minimum leaf size 20, learning rate 0.12 and L2 penalty 2. The catalog disposition, host ID, names and vetting flags never enter the predictors.

The shared baseline contains period, depth, duration, estimated planet radius, equilibrium temperature, insolation, stellar temperature, surface gravity and stellar radius. Kepler adds impact parameter.

| Derived input | Calculation |
|---|---|
| Transit duty cycle | Duration in hours / (24 × period in days) |
| Period-normalized duration | Duration in hours / cube root of period in days |
| Radius ratio | Planet radius in Earth radii / (109.1 × stellar radius in solar radii) |
| Depth consistency | Depth in ppm / (1,000,000 × radius ratio squared) |

Missing or nonpositive operands give a missing derived value. Catalog fits can couple radius and depth. These features may encode survey processing and follow-up selection. This experiment measures catalog classification on resolved objects, with no independent validation on future discoveries or raw light curves.

## Original Space Apps work

The [TensorFlow trainer](train_models.py) contains DNN, 1D CNN and LSTM definitions. The revised script reads the bundled CSV, excludes candidates and uses separate host folds for training (2–4), validation (1) and testing (0). CNN and LSTM here operate on ordered table columns, with no time-series interpretation. These optional models have not been re-benchmarked. The earlier 82.49% ensemble result used a different target and split and is not comparable.

To try the optional neural experiment in a fresh Python environment, run `python -m pip install -r requirements.txt` then `python train_models.py` from the root. Training writes local weights, a scaler and metadata under models/ and replaces the historical metadata there. The original Flask prototype, comparison scripts and historical outputs are separate from the atlas. Trained neural weights are excluded by .gitignore.

**NASA Space Apps Challenge 2025 team**  
Daud Shahbaz (Team Lead) · Abdul Muizz (Strategy Lead) · Aswad Sheeraz (AI Lead) · Sameed Irfan (Web Lead) · Abiha Azhar (Documentation Lead) · Maheen Sajid (Demo Lead)


DM Sans is bundled under the [SIL Open Font License](DM-Sans-OFL.txt).
