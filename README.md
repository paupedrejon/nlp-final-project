# Lexical, Dense and Hybrid Retrieval under Paraphrasing for Scientific Fact-Checking

NLP final project — Pau Pedrejón, Università degli Studi di Milano.

This project studies evidence retrieval for scientific claims on [SciFact](https://github.com/allenai/scifact). It compares BM25, a pretrained MiniLM dense retriever and an equal-weight hybrid. It also examines paraphrase robustness and evaluates pretrained NLI models on gold evidence independently of retrieval.

## Setup

Use Python 3.12 (the version used for the experiments) or a compatible Python version. From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: ` .\.venv\Scripts\Activate.ps1 `
- Linux/macOS: `source .venv/bin/activate`

Then install the dependencies and download the SciFact dataset:

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
```

The dataset is extracted to `data/scifact/` (the downloader skips existing data). Sentence-Transformers downloads pretrained models from Hugging Face when required; an internet connection and sufficient disk space for model weights are needed on the first run. Corpus embeddings are cached in `outputs/cache/`. If the corpus text or encoding model changes, delete the corresponding cached embeddings before re-evaluation.

## Reproduce the experiments

Run the following commands from the repository root, in order.

```bash
# Optional: inspect dataset structure and baseline train retrieval
python scripts/inspect_data.py
python scripts/evaluate_bm25.py
python scripts/evaluate_dense.py

# Main development retrieval evaluation
python scripts/evaluate_dev.py

# Original paraphrase stress test
python scripts/evaluate_stress.py

# Sensitivity check on separately reviewed paraphrases
python scripts/evaluate_stress_reviewed.py

# Original NLI baseline and extended verifier comparison
python scripts/evaluate_verifier.py
python scripts/compare_verifiers.py

# Analysis and figures
python scripts/final_analysis.py
python scripts/inspect_errors.py
python scripts/generate_report_figures.py
```

**Important:** do not run `scripts/export_stress_claims.py` during reproduction: it creates a fresh CSV template and can overwrite the completed original paraphrases. Both stress CSV files are committed input data, not generated outputs.

### Evaluation protocol

- **Corpus:** 5,183 scientific abstracts. Retrieval on development uses the 188 claims with non-empty annotated evidence out of 300 total claims. The title and abstract are concatenated for each retriever.
- **BM25:** lexical retrieval with a lowercased alphanumeric tokenizer.
- **Dense:** `sentence-transformers/all-MiniLM-L6-v2`, normalized vectors and cosine similarity; no SciFact fine-tuning.
- **Hybrid:** per-query min–max normalization of scores, then an equal-weight linear combination (alpha = 0.5, not tuned).
- **Metrics:** Hit@K measures whether at least one annotated gold document is in the first K results. Document Recall@K measures the fraction of all gold documents retrieved in the first K results, averaged across claims. MRR averages the reciprocal of the first relevant document's rank. The earlier train and stress evaluations report Hit@K (formerly called Recall@K in this project).
- **Stress test:** the first 100 eligible DEV claims, with AI-assisted paraphrases and the same gold document IDs. The original and separately reviewed paraphrases are evaluated without changing the retrievers. The review is post hoc and AI-assisted, not independent human validation.
- **Verification:** 338 DEV evidence annotations (216 SUPPORT and 122 CONTRADICT), using the labeled rationale sentences as premises and the claims as hypotheses. Compare `cross-encoder/nli-deberta-v3-small` and `cross-encoder/nli-deberta-v3-base` with three-way predictions and forced binary predictions; the latter is conditional on gold evidence and is not an end-to-end fact-checking result. The constant SUPPORT baseline provides a comparison. Macro-F1 is averaged over SUPPORT and CONTRADICT.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/*_train_results.csv` | Training-claim retrieval baseline results |
| `outputs/*_dev_results.csv` | Per-claim retrieval results |
| `outputs/retrieval_dev_metrics.csv` | DEV Hit@K, document Recall@K, MRR and rank statistics |
| `outputs/stress_test_results.csv` | Original stress-test results |
| `outputs/stress_test_reviewed_results.csv` | Separate reviewed-paraphrase results |
| `outputs/verifier_dev_results.csv` | Original small-model three-way gold-evidence verification |
| `outputs/verifier_comparison.csv` | Predictions for both NLI models and decision rules |
| `outputs/final_metrics.json` | Summary used for the original experiment figures |
| `outputs/figures/` | Retrieval, original stress and original verifier confusion figures |

Most generated outputs are ignored by Git; the scripts regenerate them. `scripts/inspect_errors.py` prints reproducibly selected qualitative examples from the original experiment and the NLI comparison. The main DEV metric summary may be tracked separately for reference.

## Report

The report source is `paper/main.tex`, with its bibliography in `paper/references.bib`. The final report figures under `paper/figures/` are generated by `scripts/generate_report_figures.py` from `paper/report_metrics.json`, which records the aggregate values printed by the evaluation runs. If experiments are modified, update that summary from the new outputs before regenerating these figures. Build in the paper directory using a LaTeX distribution with pdfLaTeX and BibTeX installed:

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Copy the resulting `paper/main.pdf` to the repository root as `report.pdf`.

## Project layout

- `data/` — downloaded dataset, original and reviewed stress queries, review log
- `src/` — data loading, retrieval, verification and metric functions
- `scripts/` — download, evaluation and analysis entry points
- `outputs/` — regenerated experiment results, cache and figures
- `paper/` — LaTeX report and bibliography

Reference: Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020, [ACL Anthology](https://aclanthology.org/2020.emnlp-main.609).

AI assistance: ChatGPT was used for planning, explanations, paraphrase generation and review, code drafting and report editing; Cursor was used for earlier implementation and refactoring. See the report for the full disclosure.
