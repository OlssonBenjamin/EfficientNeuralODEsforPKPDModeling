# Efficient Neural ODEs for PK/PD Modeling

Code, data and trained models for *Efficient Neural ODEs for PK/PD Modeling with Robust Extrapolation to Novel Dosing Regimens* (Olsson, Torstensson, Haghir Chehreghani, Sunnåker). [AUTHORS: journal, year, DOI once published.]

Release v1.0 of this repository corresponds to the revised manuscript and is archived on Zenodo: [AUTHORS: Zenodo DOI].

## Repository layout

| Folder | Contents |
|---|---|
| `PKPD R and CPP files/` | mrgsolve model files (`.cpp`) and the R scripts that simulate the data |
| `Training Data/` | Covariates and simulated trajectories (zipped) for the three training arms |
| `Dose Size Data Zipped/` | Test set 1: 9 doses q24h of 0, 25, …, 250 mg (zipped trajectories) |
| `Dose Size Data/` | Covariates for test set 1; unzip the trajectories here (see below) |
| `Num Dose Data/` | Test set 2: 0–15 doses of 75 mg q24h (covariates and zipped trajectories) |
| `Comparison Models/` | Training scripts: `PK Models/`, `PD Models/` (neural ODE, RNN, MLP) and `Flow Matching/` |
| `Saved Weights/` | Trained weights (PyTorch state dicts) for every model and seed |
| `Model Comparison Scripts/` | Evaluation (`Dose_Concentration_MSE_*`, `Num_Dose_MSE_*`) and plotting (`Plotting_*`) scripts |
| `Evaluation Results/` | Stored test MSEs: one `.npy` file per model, output (PK/PD), test set and seed |
| `Figures/` | Figures in the paper |
| `Realistic Trajectory/` | Physiologically constrained neural ODE (Figure 5) |
| `Shap/` | Covariate-importance analysis (Figure 6) |
| `Reproduction/` | Independent re-evaluation of the saved weights; produces Tables S3 and S4 |

File naming: `PK_PD_<dose>_<interval>_<n doses>_<n subjects>.csv` (or `PKPD_…` in `Num Dose Data/`) holds trajectories; the same name without the prefix holds covariates. `_WT_AGE_SEX` marks the main data set and `_WT` the weight-only data set.

## Setup

- Python 3.13: `pip install -r requirements.txt`
- R 4.5.1 with mrgsolve 2.0.1, dplyr, ggplot2 and dmutate (data simulation only)

Run every script from the repository root; all paths are relative to it.

## 1. Simulate the data (optional; all data are included)

`Population_Covariates.R` simulates one data set per run from `pkpd_covariates.cpp`. Before each run, set the seed, the dose (`amt`), the number of additional doses (`addl` = number of doses − 1) and the output file names:

| Data set | Seed | Regimen | Interindividual variability |
|---|---|---|---|
| Training, placebo | 10 | 10 × 0 mg q24h | On |
| Training, 50 mg | 11 | 10 × 50 mg q24h | On |
| Training, 100 mg | 12 | 5 × 100 mg q24h | On |
| Test set 1 (dose size) | 100 | 9 × 0–250 mg q24h | Off |
| Test set 2 (number of doses) | 1000 | 0–15 × 75 mg q24h | Off |

Interindividual variability (log-normal on CL and V; variances 0.1 and 0.3, correlation 0.8) is switched on by uncommenting the two `omat(...)` lines near the top of the script. Training data are simulated with it; test data without it, so test targets are typical-individual trajectories. The weight-only data set (`pkpd_covariates_WT_Only.cpp`, `Population_Covariates_WT.R`) uses the same seeds per arm.

All seeds were verified against the covariate files in this repository.

## 2. Unzip the trajectories

The training and evaluation scripts read uncompressed CSV files:

```bash
for f in "Training Data"/*.zip; do unzip -o "$f" -d "Training Data"; done
for f in "Dose Size Data Zipped"/*.zip; do unzip -o "$f" -d "Dose Size Data"; done
for f in "Num Dose Data"/*.zip; do unzip -o "$f" -d "Num Dose Data"; done
```

## 3. Train the models (optional; all weights are included)

Each script in `Comparison Models/PK Models/` and `Comparison Models/PD Models/` trains one model for the seed set at the top of the file (`seed = …`) and writes `Saved Weights/<model>_<pk|pd>_<seed>`. The paper uses seeds 0–4 for PK and 0, 1, 3, 4, 5 for PD. The neural ODE is integrated with explicit Euler, Δt = 1 h (PK) and 2 h (PD).

The training-time comparison (305.4 vs 18.2 min) used a separate PK neural ODE run with `step_size=0.1` in `NODE_BackProp_Solver_PK.py`, matching the flow-matching model. Its weights are not used elsewhere.

`Comparison Models/Flow Matching/Flow_Matching_PK.py` trains the flow-matching model and writes `Saved Weights/flow_matching_model_1`. The script sets no random seed, and each run overwrites the file.

## 4. Evaluate and plot

```bash
python "Model Comparison Scripts/Dose_Concentration_MSE_Node_Solver_PK.py"   # and the other Dose_Concentration_MSE_* / Num_Dose_MSE_* scripts
python "Model Comparison Scripts/Plotting_Data_Dose_Size_PK.py"              # and the other Plotting_Data_* scripts
```

The evaluation scripts write `Evaluation Results/*.npy`; the plotting scripts read these and write `Figures/*.pdf`. Each MSE is computed over 100 test subjects × 35 sampling times, comparing each subject's prediction with that subject's simulated trajectory. Lines show the mean over five training runs and bands ±1 standard deviation.

## 5. Reproduction checks and supplementary tables

`Reproduction/` re-implements the three architectures independently, loads the saved weights and re-evaluates them. It reads the zipped test data directly, so step 2 is not needed.

```bash
python Reproduction/eval_individual.py      # checks the dose-size MSEs; per-subject errors -> Reproduction/individual_eval.json
python Reproduction/table_s3.py             # Table S3: per-subject RMSE as % of each subject's range
python Reproduction/eval_flow_matching.py   # Table S4: flow-matching model vs backpropagation-trained models
python Reproduction/eval_num_dose.py        # checks the number-of-doses MSEs
```

With the versions in `requirements.txt`, every stored MSE is reproduced to within 2×10⁻⁵ relative error, apart from the PD RNN at 200–250 mg in one run (at most 0.5%).

## License

[AUTHORS: e.g. MIT; see `LICENSE`.]

## Citation

[AUTHORS: citation once published.]
