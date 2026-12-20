# Replication package: *Who Will Teach? Mentor Time and the Codification of Knowledge in an Aging Workforce*

## Overview

This package contains the data and the code behind every number, table and figure of the paper and its Online Appendix.

One command reproduces them from the data and the saved results, checks each against the copy shipped here, and compiles the paper:

```
pip install -r requirements.txt
python run_all.py
```

It takes about two minutes plus three LaTeX passes, needs no network access, and writes only inside this folder. A clean run ends with

```
LaTeX: exit 0; build/WhoWillTeach.pdf, 63 pages; '??' in the text: 0

All steps ran and every output reproduces.
```

The quantitative results come from convex programs solved over the years 2025 to 2299. Their solutions are saved in `results/`;
`run_all.py` starts from them. The programs that produce them are in `solve/` and `model/`, and `python run_solve.py` re-solves them
(several hours; see "Re-solving the saved results").

## Data availability and provenance

All data are public aggregate statistics: published tables of Japanese government agencies, the National Institute of Population and
Social Security Research (IPSS), the Japan Institute for Labour Policy and Training (JILPT) and the United Nations. No microdata and no
confidential data are used.

The raw files are included as downloaded, except for their document properties: the names of the agency staff who saved them, the
folders they were saved from and the printer settings were removed (`tools/clean_metadata.py`); sheets, cells and formats are
unchanged. Each source folder's `_catalog.json` records the file's e-Stat identifier (`stat_infid`) or its address, and its SHA-256 as
downloaded. `data/metadata_cleaning.csv` lists the cleaned workbooks with their SHA-256 as downloaded and as shipped, and
`data/raw/MANIFEST.md` gives the SHA-256 of every raw file as shipped; the first step of `run_all.py` checks the raw files against
both. `python tools/clean_metadata.py compare ORIGINAL FILE` checks a shipped workbook against a fresh download. The download scripts
(`survey/fetch_hrd.py`, `survey/fetch_shuro_retention.py`, `survey/estat.py`, `evidence/code/industry_fetch.py`) are included for the
record; replication does not need them.

| Source | In this package | Used for |
|---|---|---|
| Ministry of Health, Labour and Welfare (MHLW), Basic Survey of Human Resources Development (能力開発基本調査), FY2006–FY2025 | `data/raw/hrd/` | The survey facts of Section 4.1 and Online Appendix E |
| MHLW, Basic Survey on Wage Structure (賃金構造基本統計調査), 2006–2025 | `data/raw/bsws_industry/`; 2025 Table 20 in `data/sources/wage_table20.xlsx` | Experienced workers per entrant; wages |
| MHLW, General Survey on Working Conditions (就労条件総合調査), 2006–2014 | `data/raw/shuro_retention/` | Continued employment past the mandatory age |
| MHLW, Survey on Employment Trends (雇用動向調査), 2025; 2009–2025 for the industry test | `data/sources/mhlw/`; extracts in `evidence/data/` | Departures by age; the industry test |
| MHLW, Monthly Labour Survey, FY2025 | values typed in `survey/extract_sources.py` | Hours worked a year |
| Statistics Bureau of Japan, Population Estimates, 2018 and 2025 | `data/sources/sb/` | Residents by age |
| Statistics Bureau of Japan, 2020 Population Census, detailed sample tabulation | `data/inputs/occupational_proxies.csv`; tables listed in `data/inputs/data_inventory.csv` | Occupational shares of manufacturing positions |
| IPSS, Population Projections for Japan (2023 Revision); Population Statistics of Japan | `data/raw/ipss2023/`, `data/raw/ipss_births/` | Projected population; births |
| Employment, residents and departures by age, 2025–2070 | `data/inputs/demographic_paths.csv`, built from the sources above (`data/inputs/data_inventory.csv`) | The demography of the annual application |
| JILPT, surveys of manufacturers, 2018 and 2025 | published tabulations: `data/inputs/jilpt_by_size.csv`, `evidence/out/industry_jilpt*.csv` | The shortfall; the table of documentation by firm size |
| United Nations, World Population Prospects 2024, medium variant | extract in `evidence/data/wpp2024_seven_countries.csv` | The seven-country table |
| Cabinet Office, national accounts, FY2024 | `data/sources/cao_sna_2024.xlsx` | Value-added comparator |
| JIP Database 2023, depreciation rates | extracts in `evidence/data/jip_delta.csv`, `jip_sector_delta.csv` | The industry test |

**Not redistributed.** Three PDF publications (a JILPT research report and two MHLW summaries) are cited in the paper and available
from their publishers; `data/sources/download_hashes.csv` gives the SHA-256 of the copies used. The raw workbooks of the industry test
(about 130 MB) are downloaded again by `evidence/code/industry_fetch.py`; the extracts used are in `evidence/data/`. The full UN and JIP
files are not included; the extracts used are.

## Computational requirements

- **Python 3.13** with the packages of `requirements.txt`. `requirements-lock.txt` pins the packages of `requirements.txt` and
  everything they depend on, at the versions that produced the saved results; the saved solver outputs (`*.pkl`) load with these versions of numpy and pandas.
- The convex programs use CLARABEL, with SCS as a second solver, through cvxpy; the linear programs use HiGHS through
  `scipy.optimize.linprog`. PyMuPDF is optional: without it `run_all.py` skips its check for "??" in the compiled PDF.
- **Solver versions** of the saved results (as pinned in `requirements-lock.txt`): CLARABEL 0.11.1, SCS 3.3.1 and cvxpy 1.9.2 for the
  convex programs; HiGHS 1.15.1 (highspy) with SciPy 1.18.0 for the linear programs; numpy 2.5.2 and pandas 3.0.5.
- **A TeX distribution** with `pdflatex` and the packages the manuscript loads: newpx, natbib, hyperref, tikz and pgfplots, microtype,
  booktabs, caption, enumitem, float, geometry and xcolor. Every figure is TikZ or pgfplots; the references are typed in the file.
- Nothing is platform-specific. The results were produced on Windows 11 with 12 cores.

| Task | Command | Time |
|---|---|---|
| Reproduce, check and compile | `python run_all.py` | about two minutes |
| Re-solve the saved results | `python run_solve.py` | about seven hours on 7 workers (about 0.3 GB of memory each) |

## What `run_all.py` does

It runs these steps, then compares every output file with the copy shipped here (text exactly, apart from line endings and a byte-order
mark; numbers in CSV and JSON files to a relative tolerance of 1e-9) and compiles `manuscript/` three times in `build/`:

1. `survey/check_raw.py`: the raw files against `data/raw/MANIFEST.md` and the SHA-256 recorded at download;
2. `survey/build_panel.py`: the survey panels (`data/*.csv`);
3. `survey/industry_regressions.py`: the industry-panel regressions and the survey series of the text (`data/industry_regressions_output.txt`);
4. `survey/experienced_per_entrant.py`, `survey/two_date_shortfall.py`, `survey/jilpt_by_size.py`: statements of the text (`output/survey/`);
5. `survey/extract_sources.py`: inputs typed from the public workbooks (`data/sources/*.csv`);
6. `evidence/code/countries_pressure.py`, `countries_sensitivity.py`, `industry_run.py`: the seven-country table and the industry test (`evidence/out/`);
7. `report/make_generated.py`: the demography (`output/demography.json`) and the 15 files that the manuscript reads (`manuscript/generated/`).

`python run_all.py --no-latex` skips the compilation; `python run_all.py --latex-only` compiles `manuscript/` as it is. From
`manuscript/`, `pdflatex WhoWillTeach.tex` run three times compiles the paper by hand; `generated/` must sit next to it.

## What the manuscript reads

All 15 files of `manuscript/generated/` are written by `report/make_generated.py` from `results/`, `data/inputs/` and `data/raw/`:

| File | In the paper |
|---|---|
| `numbers_benchmark.tex` | the numbers of the text that come from the quantitative analysis |
| `numbers_demography.tex` | the demographic inputs of the annual application |
| `fig_cutoff_k.tex`, `fig_transition.tex`, `fig_pressure_curves.tex`, `fig_breakeven.tex` | Figures 3, 4, 5 and 6 |
| `plants_rows.tex`, `plants_capped_rows.tex` | Table 3 |
| `policy_rows.tex`, `retention_rows.tex`, `sensitivity_rows.tex` | Tables 4, 5 and 6 |
| `tools_short_rows.tex`, `tools_reference_rows.tex` | Table G.1 |
| `fstar_rows.tex`, `closure_rows.tex` | Tables I.1 and I.2 |

**Numbers typed in the manuscript** and where they come from:
- Model inputs and illustrations (Table 1, Figure 1, Table 2, Table A.1): parameters, stated in the text.
- The table of documentation by firm size: `data/inputs/jilpt_by_size.csv`; `survey/jilpt_by_size.py` checks the typed table against it.
- The seven-country table: `evidence/out/countries_summary.csv`. The industry test: `evidence/out/industry_*.csv`.
- Table F.1: `data/inputs/demographic_paths.csv`. Table F.2 and Figure 2: `output/demography.json`.
- Survey facts and the industry regressions: `data/industry_regressions_output.txt` and `output/survey/`.
- The stationary rule in Online Appendix I: `results/benchmark/stockflow/stationary/stationary.csv`.
- Records held without a position: `results/records_held_unused/comparison_with_benchmark.csv` and `unused_records.csv`.
- "Numerical status" (Online Appendix G): the solver logs under `results/benchmark/` (counted by `report/solver_status.py`), except the
  log of the welfare values of the durability reading, `results/benchmark/out/documentation_welfare_solver_log.csv`, which is outside
  those counts: `solve/durability_shift.py` shifts each of its solves of reduced accuracy by the gap between its primal and dual
  objectives, in the direction that moves a printed value most, and writes the result to `results/benchmark/out/durability_shift.json`
  (a few minutes; it is a step of `run_solve.py`, not of `run_all.py`); the cutoffs
  of `results/benchmark/cell_tables/lp_check.csv` and `results/benchmark/extensions/theorem_check.csv`, and the two checks of `checks/`:
  `python checks/mentor_price_unique.py` (and `... contracting`) and `python checks/three_price_sets.py` write `checks/out/`. They take
  under a minute each and are not run by `run_all.py`: on another processor their CSV files differ at the solvers' accuracy, while the
  conclusions they print do not change.

Survey percentages are quoted from the publications cited.

## Re-solving the saved results

`python run_solve.py` runs the programs of `solve/` in order (`--list` shows them; `--from STEP` and `--only STEP` resume or select).
They overwrite `results/`, so run them in a copy of the package. `python run_solve.py --smoke` solves one small cell into `scratch/` to
check an installation in a few minutes.

- **The benchmark** (`results/benchmark/`): positions close where the firm chooses, records are always in use, the stock-flow law of
  motion, years 2025 to 2299, and both continuations of the workforce after 2070. Every program reads its environment from
  `solve/batch_env.py` (`BASE_ENV`).
- **Two comparisons**: positions that close at random (`solve/closures_random.py`, `results/closures_at_random/`, Table I.2) and records
  held without a position (`solve/records_unused.py`, `results/records_held_unused/`).
- Every convex program is solved with CLARABEL and re-solved with SCS, except where "Numerical status" says otherwise; each program
  writes a solver log next to its results.

## Layout

| Path | Contents |
|---|---|
| `run_all.py`, `run_solve.py` | The two commands above |
| `manuscript/` | `WhoWillTeach.tex` and the 15 files it reads (`generated/`) |
| `report/` | The program that writes `manuscript/generated/` from the saved results |
| `model/` | The solver: the annual economy, the general planner, the relay |
| `solve/` | The computations behind `results/` |
| `results/` | The saved solutions and their solver logs |
| `survey/` | The survey data: raw-file checks, panels, regressions, statements of the text, download scripts |
| `evidence/` | The seven-country calculation and the industry test (`code/`, `data/`, `out/`) |
| `checks/` | Two checks of the numerical statements, with their outputs |
| `data/` | `raw/` (as downloaded, document properties removed), `sources/` (public workbooks and extracts), `inputs/`, the survey panels, and `metadata_cleaning.csv` |
| `output/` | Outputs of `run_all.py` other than the generated files |
| `tools/` | `clean_metadata.py` (removes the document properties of the agency workbooks; compares a workbook with a fresh download) |
