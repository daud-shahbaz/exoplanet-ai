# Exoplanet AI

Explore **19,073 catalog entries** from Kepler, TESS and K2. Click a signal to inspect its measurements, search by host, or compare classifiers trained with and without derived transit features.

## Explore the project

| View | What you can do |
|---|---|
| Atlas | Select a point on the orbital period and radius plot to inspect a signal and its host. |
| Catalog | Search by object or host, filter by disposition and export matching records. |
| Models | Compare neural networks and boosted trees. Adjust the tree cutoff to see false alarms and missed planets. |
| About | Read the methodology, team credits and data sources. |

The Kepler CNN reached **90.98% accuracy** on 7,585 resolved objects. On TESS, averaging neural and tree scores reached **83.84%** on 2,562 resolved objects. The K2 study covers only 762 resolved objects with complete inputs. Scores describe catalog classifications, not confirmed discoveries.

## Run locally

With Python 3.10+ and Node.js 20+ installed, no extra packages are needed to view the app.

```sh
git clone https://github.com/daud-shahbaz/exoplanet-ai.git
cd exoplanet-ai
python build.py
```

Open **index.html** after the build. [build.py](build.py) reads the three raw October 2025 CSVs in [Dataset](Dataset), then [study.js](study.js) trains the tree models and writes catalog.js and [study.json](study.json). The generated catalog is excluded from Git and rebuilt for each deployment. The older atlas.html and benchmark.json cover the original Kepler baseline only. Run `node benchmark.js --check` to verify that baseline.

## Vercel deployment

Import this repository in Vercel with `main` as the production branch and the repository root as the project directory. The [configuration](vercel.json) runs `python3 build_site.py` and serves `dist/`. The build uses Python's standard library and Node.js. PyTorch training is separate from deployment.

To check the production build locally, run `python build_site.py` and then `python -m http.server 8417 --directory dist`. Open [the local site](http://localhost:8417/). The [build script](build_site.py) copies eight browser assets, including the generated catalog and precomputed neural metrics. Checkpoints and training exports stay outside the public directory.

## PyTorch deep learning

Run the following after `python build.py` in a Python environment with NumPy and PyTorch. The browser reads the precomputed [results](neural-results.json) through neural.js. Retraining is optional.

```sh
python -m pip install numpy torch
python train_torch.py
python audit_torch.py
python predict_torch.py
python predict_torch.py --mission Kepler --object K01861.01
```

[Training](train_torch.py) produces 60 local checkpoints and three prediction CSVs in torch_runs/. Each checkpoint includes model weights, input width and training-fold normalization parameters. [Replay](predict_torch.py) loads those checkpoints and checks the exported scores. [Audit](audit_torch.py) independently verifies accuracy, ROC-AUC, ensemble arithmetic and host separation. Regenerating the build and rerunning training replaces the local outputs. The historical TensorFlow experiment is separate.

### Held-out results

Accuracy at a 0.50 cutoff, with ROC-AUC in parentheses. The larger-class reference predicts the more frequent resolved disposition. Missions are evaluated separately.

| Model | Kepler | TESS | K2 subset |
|---|---:|---:|---:|
| Majority | 63.80% | 50.55% | 73.49% |
| DNN raw | 89.49% (0.9593) | 80.64% (0.8827) | 83.73% (0.8746) |
| DNN | 90.38% (0.9634) | 81.54% (0.8954) | 83.99% (0.8725) |
| CNN | 90.98% (0.9661) | 81.97% (0.8959) | 83.46% (0.8773) |
| LSTM | 90.49% (0.9645) | 78.84% (0.8616) | 84.78% (0.8654) |
| Neural mean | 90.93% (0.9666) | 82.36% (0.8962) | 83.99% (0.8724) |
| Trees | 90.05% (0.9617) | 83.02% (0.9017) | — |
| Hybrid | 90.93% (0.9674) | 83.84% (0.9082) | — |

The baseline DNN uses the original columns with the same signed log transform and fold-specific normalization as the enhanced models. The other DNN, 1D CNN and LSTM include the additional features. Neural mean averages those three scores equally. Hybrid averages the neural mean and the engineered tree score equally. The atlas and object CSV exports retain tree scores. Neural predictions are available in the training run CSVs.

- **Kepler and TESS** use the same five held-out host groups and four additional features as the tree experiment below.
- **K2** uses default rows with positive period, stellar effective temperature and stellar radius. We exclude refuted entries and planet radius. We add relative luminosity R²(T/5772 K)⁴ and period raised to 2/3 divided by stellar radius, a proxy that omits stellar mass. Only 762 resolved objects and 440 candidates qualify. Fold assignment uses CRC32 of the catalog hostname modulo five. Different aliases for the same physical host could remain. Coverage and follow-up selection limit generalization.
- **Training** uses CPU, 20 fixed epochs, AdamW (learning rate 0.004, weight decay 0.01), batch size 256 and binary cross-entropy with logits. The seed is 142 plus the fold index. Training rows alone set median fills, means and standard deviations. Values are clipped to six standard deviations after scaling.
- **Architecture** uses a 48–24 hidden-unit head with GELU activations and dropout. The CNN first applies two width-three convolutions. The LSTM uses 12 hidden units. These models scan ordered catalog columns, so changing column order can affect results. No model here analyzes raw light curves.
- **Interpretation** is exploratory. The best observed cross-validation result is not an independent estimate after model selection. Scores are uncalibrated and do not confirm candidates.

## Does feature engineering help boosted trees?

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
- **K2** · 1,806 unique default objects from 4,004 measurement rows. Radius is available for 569/580 confirmed objects but only 43/242 false positives. The tree benchmark excludes K2. The PyTorch run above uses a restricted subset. Refuted records retain a separate category.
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
