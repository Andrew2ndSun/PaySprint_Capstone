# PaySprint Capstone

Quang Tran

Master of Science in Applied Artificial Intelligence

University of San Diego · AAI 590 · Individual project

PaySprint estimates which of three events occurs within 21 trading sessions after a simulated stock entry. The price can reach the profit target first, reach the stop first, or reach neither barrier. The experiment compares historical outcome frequencies, logistic regression, a random forest, and a small feedforward neural network.

The repository is available at [Andrew2ndSun/PaySprint_Capstone](https://github.com/Andrew2ndSun/PaySprint_Capstone).

## Setup

Use Python 3.12. From the project folder, create and activate a virtual environment, then install the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Data and exact reproduction

The reported experiment uses a frozen Yahoo Finance snapshot with eleven symbols. The input files contain adjusted daily prices, volume, dividends, splits, and repair flags from November 27, 2013 through September 29, 2026. The study itself uses 2015–2025. Earlier records provide feature history, and later records support the research demo. SPY supplies the benchmark and trading calendar.

The raw CSVs are excluded from Git. To reproduce the reported numbers exactly, obtain the original frozen snapshot from the project author and place its files in `inputs/` according to `inputs/manifest.json`. Input SHA-256 hashes in the checked-in `results/metrics.json` identify that snapshot.

For a fresh checkout without the snapshot, download a new set of inputs.

```powershell
python download_data.py
```

The downloader uses `yfinance` with `auto_adjust=True`, `repair=True`, and `actions=True`. It checks the complete date range, price values, and session alignment before publishing the files. It accepts an empty output folder or the manifest-only folder in a fresh clone, and refuses to replace existing input CSVs. To inspect a separate vendor download, use `python download_data.py --output-dir path/to/new_snapshot`.

Yahoo may revise prices or repairs after the original download. A new download can therefore produce different hashes and results. Keep a copy of the checked-in metrics before rerunning if you want to compare them with a new snapshot. The downloader requires network access. The remaining experiment runs from local data. The data interface is documented in the [yfinance documentation](https://ranaroussi.github.io/yfinance/).

## Run the experiment

Run these commands in order after the input files are available.

```powershell
python capstone.py train
python eda.py
python analyze_results.py
python -m unittest discover -v
python build_report.py
python capstone.py predict --ticker AAPL --date 2025-12-31 --model MLP
```

Training recreates the fitted models, validation comparisons, test predictions, metrics, and figures. Analysis reads those saved artifacts and produces training diagnostics and report figures. The report builder creates `PaySprint_Final_Report.docx` from the saved results and the reviewed narrative for the final experiment. After changing the data or model design, review the report narrative as well as the generated tables. The presentation and script are final delivery artifacts and should be checked against the new results after any changed experiment.

Omit `--model MLP` to use the model selected by validation Brier score. The demo prints the symbol, actual data date, model, three outcome probabilities, and research status. The example is an inference request on saved history. It does not represent a completed trade. A requested date beyond the snapshot uses the last available date, shown in `as_of`. Unsupported symbols, malformed dates, and insufficient history currently produce technical errors.

## Experiment design

The input set contains ten stocks and SPY. Each cohort contains stocks on the same decision date, with cohorts spaced 21 sessions apart. The simulated entry is the next session's open. A 5% profit target and a stop distance based on 1.5 times the modified average true range percentage define the outcome barriers. Four features use prices available through the decision close.

Training decisions fall in 2015–2021, validation in 2022–2023, and testing in 2024–2025. Incomplete windows are excluded, and labels crossing split boundaries are removed. Scaling is fitted on training data. Hyperparameters and the default model are selected using validation Brier score.

Brier score is the mean sum of squared errors across the three class probabilities. The uncertainty interval for MLP minus baseline resamples blocks of four decision-date cohorts, preserving the grouping of stocks on a date. The experiment uses ten surviving stocks, a limited later period, and daily-bar assumptions. Previous exploration of overlapping historical years also limits the independence of the evaluation.

## Files and course components

| File or folder | Purpose |
| --- | --- |
| `download_data.py` | Creates and checks a fresh vendor snapshot with the required schema. |
| `inputs/manifest.json` | Maps the eleven symbols to their CSV filenames. |
| `capstone.py` | Builds labels, splits data, trains and optimizes models, evaluates them, and runs the demo. |
| `eda.py` | Audits source coverage and missingness, then summarizes training labels and feature relationships. |
| `analyze_results.py` | Analyzes saved models and predictions, including training diagnostics and report figures. |
| `test_capstone.py` | Checks split separation, ambiguous-bar handling, and valid saved-model probabilities. |
| `paysprint/analysis/signals.py` | Calculates the four predictors alongside the trade-engine range measure. |
| `paysprint/analysis/quantitative.py` | Contains the range calculation and reused quantitative helpers. |
| `paysprint/analysis/research.py` | Builds the cohort observations from validated prices. |
| `paysprint/trading/engine.py` | Validates prices, defines barriers, and applies simulated execution rules. |
| `paysprint/config.py` | Stores shared risk and feature constants. |
| `results/` | Contains saved metrics, diagnostics, validation comparisons, EDA, and figures. |
| `build_report.py` | Builds the final Word report from the template and experiment artifacts. |
| `materials/Report_Template.docx` | Supplies the report formatting. |
| `PaySprint_Final_Report.docx` | Final report. |
| `PaySprint_Capstone.pptx` | Final presentation slides. |
| `Presentation_Script.md` | Slide-aligned narration and recording guidance. |
| `PaySprint_Project_Management_Plan.docx` | Seven-week individual project plan. |
| `requirements.txt` | Pinned Python dependencies. |

Local raw inputs, fitted model files, and detailed generated observation/prediction CSVs are excluded from Git. Training recreates the model and generated CSVs. Private QA output and Office lock files are also excluded. Load fitted `joblib` artifacts only from a trusted run.

## Final submission

The individual report is limited to ten pages including figures and references. Record a presentation lasting three to seven minutes using the slides and script. The deck includes the required visualizations and a representative prediction.

Submit the final report, the GitHub repository URL, and the recorded video URL in Canvas. The repository must be public or shared with the instructor. This project uses raw Python files, so there are no notebook PDF exports to submit.
