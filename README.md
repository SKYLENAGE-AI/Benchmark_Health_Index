# Benchmark Health Index (BHI)

BHI is a data-driven framework for evaluating and ranking LLM benchmarks rather than models. It combines three complementary dimensions:

- **Capability Discrimination**: Measures how effectively a benchmark distinguishes models with different capabilities using the Robust Coefficient of Variation (RCV) and Effective Differentiation Ratio (EDR).
- **Anti-Saturation**: Evaluates the remaining performance headroom and projected saturation trends of a benchmark.
- **Impact**: Measures benchmark adoption weighted by model capabilities.

The three dimensions are normalized and aggregated using the objective CRITIC weighting method to produce the final Benchmark Health Index.

This repository provides the complete BHI implementation, supplementary experimental analyses, historical research results, and documentation for applying BHI to custom evaluation datasets.

## Repository Contents

The repository contains:

- **Core BHI implementation**: Data preprocessing, LOBO capability calibration, metric calculation, CRITIC weighting, and final benchmark ranking.
- **Supplementary experiments**: Parameter sensitivity, robustness evaluation, ablation studies, correlation analysis, cold-start analysis, and temporal stability.
- **Research results**: Historical BHI rankings, component scores, experimental tables, and figures associated with the NeurIPS 2026 study.
- **Documentation**: Installation instructions, input specifications, experiment commands, and result interpretation.

### Historical Results

The `data/output/` directory organizes the research results into the following groups:

| Group | Description |
|---|---|
| `april_baseline/` | April 2026 baseline: 117 models and 158 ranked benchmarks |
| `june_historical/` | June 2026 historical snapshot: 133 models and 185 ranked benchmarks |
| `experiments/` | Sensitivity, robustness, ablation, correlation, cold-start, coverage, and temporal analyses |
| `figures/` | Research figures and visualizations |

Detailed numerical tables are available in [PAPER_RESULTS_SUMMARY.md](docs/PAPER_RESULTS_SUMMARY.md).

## Installation

The implementation was validated using Python 3.13.2 and the dependencies specified in `requirements.txt`.

Create a Python virtual environment:

```bash
python -m venv .venv
```

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run BHI on Your Dataset

BHI accepts a wide-format CSV containing model evaluation scores and associated metadata.

Place your dataset at `data/input/benchmark_matrix.csv`, or specify another CSV path through the command-line interface.

The expected data format, metadata conventions, score normalization rules, and benchmark eligibility requirements are described in [INPUT_SCHEMA.md](docs/INPUT_SCHEMA.md).

Run the main BHI pipeline:

```bash
python main.py --input data/input/benchmark_matrix.csv --output-dir data/output/local_runs/my_snapshot --snapshot-date YYYY-MM-DD
```

Use a new or empty output directory for each execution.

The `--snapshot-date` argument records the evaluation snapshot date for provenance purposes and does not change the BHI equations.

## Benchmark Grouping and Scoring

See [the BHI methodology guide](docs/METHODOLOGY.md) for name normalization, family grouping, primary-strategy selection, scoring formulas, and limitations.

## Daily Web Crawler: Vendor Benchmark Reports

The daily Web job reads benchmark tables from the first-party release reports and model cards listed in [the source registry](web_app/vendor_report_sources.py). The dashboard relies on the daily scheduler to refresh the snapshot. For local bootstrapping, run:

```bash
python -m web_app.server --init
```

Every daily run first checks OpenAI's release feed, the Anthropic and Google DeepMind sitemaps, and the official Hugging Face organizations for recent models such as Qwen, Kimi, GLM and DeepSeek. The crawler tries the newest matching releases without requiring a version change in the registry. Inaccessible publications and publications without machine-readable scores are reported separately; previously verified reports stay available from cache. Crawler status, task logs, and raw operational diagnostics are available only from the server, not from the public HTTP API.

The crawler accepts structured HTML and Markdown tables with identifiable model columns or rows, plus selected OpenAI charts that publish literal aggregate score data with explicit percentage units. It does not infer scores from pixels or PDF-only reports. Unmarked numbers are accepted only for configured or recognized percentage-like metrics. Explicit `(Elo)` values and individually configured unbounded indexes retain their raw scale; an `Index` name alone does not specify a score unit. Qwen’s official article API is discovered alongside Hugging Face model cards. For Qwen4-Max, the published Work360 overall scores are ingested from prose with a source locator; the separate raster-only comparison figure is flagged rather than treated as a structured score table.

On the [DeepSeek V4.1 Flash 1214 card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#introduction), SWE-sweep and THU-ResearchMath use a 0–100 scale. The OSWorld V2.1 asterisks identify the 82-task offline subset. Unmarked results cite different vendor reports and are retained individually, not compared with one another or with the offline subset. If that footnote or table becomes unreadable, only a cache parsed with this distinction can be reused.

The dashboard groups benchmark families into one visible entry and lists their scoring strategies and sources in the detail drawer. New snapshots are grouped automatically using normalized names and recognized scoring/protocol qualifiers (e.g. Pass@1, EM, few-shot, and tool use). Unknown qualifiers, versions and subsets are not guessed; deliberate exceptions are explicit. Run `python -m web_app.audit_benchmark_groups` to inspect the groups and potential spelling aliases that still need review. The row displays the declared primary strategy's BHI, not an average or a maximum over strategies. The independent official board collector runs as part of the daily refresh and reports source health and rank eligibility; agent-only submissions are not treated as base-model scores.

Daily vendor observations are kept separate unless an adapter or a reviewed entry in [the verified report protocol registry](web_app/verified_report_protocols.json) identifies a shared scoring protocol. A name or metric-unit match is not sufficient. The registry matches the exact publication URL, raw table row and disclosed conditions, and links the methodology proof. Confirmed matches recompute a single score row with the union of observed models. For a model with different reported scores under the same verified settings, use the highest reported score and keep every value and source in the evidence; do not choose a maximum across different or unresolved settings. Version, subset, harness, tools, score scale, and disclosed scoring conditions remain part of the scoring identity. Reasoning effort is provenance, not a benchmark identity or a separate model. The ranking uses the highest reported fixed effort per model and benchmark, not the highest score. Lower-effort observations remain visible as evidence. Equal scores at the selected effort count once; conflicting scores at that effort are retained as evidence and excluded rather than averaged. Observed rows do not overwrite raw historical/demo rows or get synthetic fills. Different official-board or report protocols remain separate scoring rows; only the visible family groups them. Where a report covers the same identity as a legacy/demo row, the old row cannot replace the report's observations. Source rows are retained in the raw matrix. The observed daily ranking excludes any cell without matching observed evidence. Legacy/demo cells remain in the working matrix for audit, not in the published ranking input. An immutable generation archives the exact ranking input, score ledger, results, and hashes; the latest pointer changes only after coverage and default-sandbox parity checks complete. Historical research snapshots remain available as separate results and do not borrow newer model scores. The retired `Terminal-Bench-V3` and `Terminal-Bench-Hard` proxies are removed from new daily inputs: a different version's scores are never used to manufacture official outcomes. Verified report rows keep their original version and protocol. Vendor rows go through the same BHI eligibility checks as other rows (including the minimum of three valid model observations).

For auditing, `/api/download/csv?snapshot=latest_daily&file=vendor_report_evidence.json` returns the report URL, table/row/column locator, model and benchmark labels, original score text, and cache status. Conflicting scores for the same row and model are retained as evidence but excluded from the matrix. Benchmark detail responses also expose the relevant observations in `vendor_report_evidence`.

## Output Files

The main pipeline produces the following files:

| Output | Description |
|---|---|
| `final_bhi_rankings.csv` | Final benchmark rankings and BHI component scores |
| `capability_discrimination_final.csv` | RCV, EDR, and Capability Discrimination results |
| `anti_saturation_results.csv` | Static, dynamic, and combined Anti-Saturation scores |
| `impact_results.csv` | Capability-weighted benchmark adoption and Impact scores |
| `benchmark_inclusion_report.csv` | Benchmark eligibility and exclusion information |
| `capabilities/` | LOBO-based model capability estimates |
| `run_metadata.json` | Execution settings, model counts, weights, and snapshot metadata |

BHI scores range from 0 to 1. Higher scores indicate stronger overall benchmark health under the evaluated model ecosystem.

The final ranking is determined jointly by Capability Discrimination, Anti-Saturation, and Impact. Scores and weights depend on the dataset and evaluated model population.

## Supplementary Experiments

The repository includes implementations of the supplementary analyses reported in the paper.

Available experiments include:

- EDR threshold sensitivity
- RCV percentile sensitivity
- Headroom factor sensitivity
- Dynamic-window sensitivity
- Static/dynamic Anti-Saturation weighting sensitivity
- Gaussian noise robustness
- Model dropout robustness
- Targeted score perturbation experiments
- Component ablation
- Indicator correlation
- Benchmark coverage analysis
- Cold-start fairness analysis
- Temporal snapshot robustness

First generate the baseline results:

```bash
python main.py --input data/input/benchmark_matrix.csv --output-dir data/output/local_runs/baseline --snapshot-date YYYY-MM-DD
```

Then run a supplementary experiment. For example, RCV sensitivity:

```bash
python scripts/run_experiment.py rcv --input data/input/benchmark_matrix.csv --baseline-dir data/output/local_runs/baseline --output-dir data/output/local_runs/rcv
```

For additional experiment commands, configuration options, and analysis-specific requirements, see [EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Validation

The executed validation matrix and numerical checks are summarized in
[VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md). Repository file integrity can
be checked with:

```bash
python scripts/verify_manifest.py
```

The web platform test suite uses package-relative imports, so run it from the
repository root with the top-level directory as the package root:

```bash
python -m unittest discover -s . -t . -p "test_*.py"
```

(`-s web_app` alone fails with `attempted relative import` errors.)

## Running the Web Platform

```bash
uvicorn web_app.server:app --host 127.0.0.1 --port 8000
```

The HTTP API is read-only: `/api/*` accepts only `GET`, and requests cannot
trigger scraping, change the schedule, upload CSVs, or run custom calculations.
Data is published by the daily scheduler. Set `BHI_DISABLE_SCHEDULER=1` for a
secondary replica so that only one process runs the daily job.

Read-only is not authentication. If the dashboard is exposed beyond localhost,
use an authenticated reverse proxy and prevent direct access to the backend.

## Repository Structure

```text
config/        Configuration and experimental defaults
data/
  input/       Input datasets
  output/      Historical research results and generated outputs
docs/          Input specifications, experiment guides, and documentation
scripts/       Experiment launchers and analysis scripts
src/           Core BHI implementation and experimental methods
main.py        Main BHI command-line entry point
requirements.txt  Python dependencies
README.md      Project documentation
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
