# NLP Analysis of 10-K Disclosures and Market Reactions

## Project Overview

This project examines whether 10-K disclosures contain predictive information about short-term stock return direction. The document-level NLP pipeline covers approximately 55,000 U.S. annual reports and compares TF-IDF, Word2Vec, and FinBERT representations. It also explores hierarchical attention and task-specific fine-tuning for long financial documents.

The original study was an individual NLP course project at the University of Michigan (SI 630, Winter 2026). The repository includes the original model results and supplementary evaluation and coefficient-based lexical analysis prepared during subsequent maintenance.

**Main findings**

* TF-IDF outperforms the majority-class benchmark on test accuracy, macro-F1, and balanced accuracy, suggesting modest predictive information in 10-K text.
* Among models with verifiable results, TF-IDF achieves the highest scores on these three metrics.
* Features assigned relatively large coefficients include business, accounting, financing, and regulatory terminology, alongside dates and company names.

## Research Question

Financial disclosures contain extensive narrative information beyond numerical financial statements. This project asks:

1. Can 10-K text predict stock return direction around the filing date?
2. How do different text representations perform on lengthy financial disclosures?
3. What types of textual features receive relatively large coefficients in the TF-IDF model?

## Data

**Source.** The `large_lite` configuration of the public Hugging Face dataset [`JanosAudran/financial-reports-sec`](https://huggingface.co/datasets/JanosAudran/financial-reports-sec). It contains SEC 10-K filings from EDGAR-CORPUS (Loukas et al., 2021), split into sections and sentences, with filing-level return labels computed from Yahoo Finance prices.

**Outcome.** The outcome is based on the firm's buy-and-hold stock return over the [t−1, t+5] window around the filing date, defined in calendar days and adjusted for weekends and market holidays. `label_5d` is the sign of that return, and the dataset's encoding is used unchanged:

| Label | Meaning |
|---:|---|
| 0 | positive return |
| 1 | zero or negative return |

Only the direction of the return is modeled, not its magnitude.

**Document construction.** The dataset is distributed at the sentence level (about 72 million sentences). `scripts/01_build_document_dataset.py` streams the data, groups consecutive sentences by filing (`docID`) in their original order, and writes one document per filing with its filing date, firm identifier (CIK), and sentence and section counts.

**Sample and splits.** The dataset's predefined training, validation, and test splits are used unchanged. No firm appears in more than one split. Filing dates range from 1994 to 2021; the validation and test filings are concentrated in 2018–2021.

| Split | Filings | Firms | Label 0 (positive return) | Label 1 (zero or negative return) | Avg. sentences | Avg. sections |
|---|---:|---:|---:|---:|---:|---:|
| Train | 52,411 | 3,738 | 24,132 | 28,279 (54.0%) | 1,284 | 18.5 |
| Validation | 866 | 468 | 368 | 498 (57.5%) | 1,831 | 19.7 |
| Test | 1,819 | 468 | 784 | 1,035 (56.9%) | 1,630 | 19.6 |

A training document contains about 35,000 word tokens on average (1.83 billion tokens in total). No data are included in this repository (see *Reproducibility*).

## Methodology

**Pipeline development.** The pipeline was first built end to end on the `small_full` configuration (214 filings) and then scaled to `large_lite` (`scripts/pilot_small_full/`). Pilot results are not reported.

**Representations and models.** The main representation methods are compared using L2-regularized logistic regression as a common downstream classifier.

| Approach | Details | Long-document handling | Code |
|---|---|---|---|
| TF-IDF | Lower-cased, English stop words removed, no stemming; three vocabularies compared (20k unigrams; 50k unigrams; 50k unigrams + bigrams with `min_df = 10`); `C = 1`, no class weighting | Full text | `04_tfidf_logistic.py` |
| Word2Vec | Skip-gram, 100 dimensions, window 5, trained on the training split only; document vector = mean of token vectors | Full text | `06_train_word2vec.py`, `07_word2vec_logistic_mean.py` |
| Word2Vec variants | SIF weighting with first-principal-component removal; standardized mean; TF-IDF-weighted mean; two alternative training settings; decision-threshold search | Full text | `07`–`11` |
| FinBERT embeddings | `ProsusAI/finbert`; filings split into chunks of 510 word pieces; token embeddings mean-pooled per chunk, chunk vectors averaged | First 8 chunks (about 4,000 word pieces) | `12_finbert_embedding_logistic.py` |
| Hierarchical Attention Network | Word- and sentence-level BiGRU encoders with attention (Yang et al., 2016) | First 30 sentences × 30 words | `notebooks/han_exploratory.ipynb` |
| FinBERT fine-tuning | Each chunk inherits its filing's label; 2 epochs, learning rate 2e-5; chunk probabilities averaged per filing | First 8 chunks | `notebooks/finbert_finetuning_exploratory.ipynb` |

**Model selection and evaluation.** Hyperparameters and classification thresholds, where applicable, were selected using validation-set binary F1 for label 1. Test performance is reported using accuracy, binary F1, macro-F1, balanced accuracy, and class-specific metrics. Majority-class and stratified random predictions serve as benchmarks. Supplementary metrics were calculated from saved results without refitting the models (`scripts/13_supplementary_metrics.py`).

**Computation.** The document-level dataset is built by streaming the sentence-level data and writing Parquet files in batches, and Word2Vec is trained from an on-disk corpus. Several downstream scripts (for example, TF-IDF and FinBERT) load complete document-level splits into memory. The transformer and HAN experiments (about 418,000 training chunks for fine-tuning) were run on GPU nodes of the University of Michigan Great Lakes cluster.

## Results

Test set, 1,819 filings. The historical F1 is binary F1 for label 1 (zero or negative return), the metric used for model selection.

| Model | Accuracy | Macro-F1 | Balanced accuracy | F1, label 1 (historical) | Share predicted label 1 |
|---|---:|---:|---:|---:|---:|
| Majority class (always label 1) | 0.569 | 0.363 | 0.500 | 0.725 | 100% |
| Stratified random † | 0.511 | 0.506 | 0.506 | 0.558 | 54% |
| **TF-IDF + logistic regression** | **0.599** | **0.554** | **0.566** | 0.695 | 75% |
| Word2Vec mean + logistic regression | 0.576 | 0.422 | 0.515 | 0.721 | 95% |
| Word2Vec SIF + logistic regression | 0.572 | 0.460 | 0.519 | 0.706 | 89% |
| Word2Vec standardized mean + logistic regression | 0.571 | 0.480 | 0.523 | 0.698 | 85% |
| Word2Vec TF-IDF-weighted mean + logistic regression | 0.562 | 0.386 | 0.498 | 0.715 | 97% |
| FinBERT embeddings + logistic regression | 0.571 | 0.515 | 0.534 | 0.680 | 77% |
| FinBERT fine-tuned (exploratory) | 0.569 | 0.363 | 0.500 | 0.725 | 100% |

† The random benchmark's accuracy and binary F1 are from the original run. Its confusion matrix was reconstructed from these values and the test class counts (a unique integer solution); the remaining metrics are derived from that matrix, not an originally saved one.

TF-IDF exceeds the majority-class accuracy by 3.0 percentage points. No significance test was performed. Embedding-based models tend to predict label 1, and fine-tuning and four additional Word2Vec configurations predict only label 1. The HAN was trained experimentally, but its numerical results are unavailable.

The full table, with class-specific precision, recall, and F1, prediction counts, and validation results, is in [`outputs/tables/model_comparison_large_lite.csv`](outputs/tables/model_comparison_large_lite.csv).

![Confusion matrix, TF-IDF + logistic regression](outputs/figures/confusion_matrix_tfidf.png)

Confusion matrices for the Word2Vec mean model and the fine-tuned FinBERT model are in [`outputs/figures/`](outputs/figures/).

## Coefficient-Based Lexical Analysis

The fitted TF-IDF logistic regression has 50,000 unigram and bigram features. Holding other features fixed, positive coefficients increase the predicted log-odds of label 1 (zero or negative return); negative coefficients favor label 0 (positive return). A coefficient's magnitude alone does not measure its contribution to a particular prediction, which also depends on the feature's TF-IDF value.

[Complete feature coefficients](outputs/tables/tfidf_large_lite_full_feature_coefficients.csv) · [Analysis script](scripts/05_tfidf_coefficient_analysis.py)

**Top features by absolute coefficient.** Dates, fiscal-period references, company and product names, and several business terms appear among the [top 20 features](outputs/tables/lexical_top20_absolute_coefficients.csv). Digits occur in 11 of the top 20, 30 of the top 100, and 49 of the top 200 features; not all digit-containing features are temporal ([diagnostic table](outputs/tables/lexical_digit_share_diagnostic.csv)).

![Top 20 features by absolute coefficient](outputs/figures/lexical_top20_absolute_coefficients.png)

**Selected financial and economic features.** These illustrative terms are not necessarily the highest-ranked features. Ranks refer to absolute coefficients across the full vocabulary ([table](outputs/tables/lexical_selected_financial_features.csv)).

| Feature | Coefficient | Direction favored | Absolute-coefficient rank |
|---|---:|---|---:|
| dividends | −1.103 | positive return | 75 |
| earnings | −1.066 | positive return | 96 |
| contracts | −1.001 | positive return | 130 |
| credit facility | −0.970 | positive return | 156 |
| repurchase | −0.956 | positive return | 166 |
| revenue | −0.568 | positive return | 994 |
| net loss | 1.048 | zero or negative return | 105 |
| decrease | 0.893 | zero or negative return | 218 |
| going concern | 0.773 | zero or negative return | 376 |
| loss | 0.757 | zero or negative return | 406 |
| risks | 0.664 | zero or negative return | 619 |
| operating expenses | 0.561 | zero or negative return | 1,028 |

![Selected Financial and Economic Textual Features](outputs/figures/lexical_selected_financial_features.png)

**Accounting and financial-reporting terminology.** Examples include *noncontrolling* (−1.371, rank 23), *lease* (1.114, rank 72), *investment securities* (1.095, rank 79), *asc topic* (−0.998, rank 132), and *gaap* (0.929, rank 187) ([table](outputs/tables/lexical_accounting_reporting_terms.csv)). Regulatory terms such as *federal* (1.094, rank 81) and *fcc* (−0.935, rank 182) also appear among the top 200 features. The vocabulary extends beyond conventional sentiment terms, although this analysis does not establish incremental predictive value over sentiment measures. Some associations are counterintuitive: *destroyed*, for example, ranks second by absolute coefficient and favors positive returns.

## Limitations

1. **Raw returns.** The outcome is based on raw rather than market-adjusted returns and can reflect market-wide and industry movements. Training and test filings overlap in calendar time, allowing date-related patterns to carry predictive weight.
2. **Predictive associations.** The results do not establish causal effects of disclosure content on returns around the filing date.
3. **Long documents and coarse supervision.** Truncation, embedding aggregation, and assigning a filing's label to each chunk may limit the models' ability to capture localized information within long documents.

## Repository Structure

```text
10-k-disclosure-nlp/
├── README.md
├── requirements.txt                     CPU dependencies
├── requirements-gpu.txt                 optional GPU dependencies
├── config.py                            paths and label definitions
├── evaluation.py                        accuracy, macro-F1, balanced accuracy, class-specific metrics
├── scripts/
│   ├── 00_setup_directories.py
│   ├── 01_build_document_dataset.py
│   ├── 02_dataset_statistics.py
│   ├── 03_random_baseline.py            stratified random and majority-class benchmarks
│   ├── 04_tfidf_logistic.py
│   ├── 05_tfidf_coefficient_analysis.py coefficient export, lexical tables and figures
│   ├── 06_train_word2vec.py             --preset base | e10_neg10_lr2e3 | vs200_w10_e5_mc5
│   ├── 07_word2vec_logistic_mean.py     --preset mean_v1 | mean_e10_neg10_lr2e3 | mean_vs200_w10_e5_mc5
│   ├── 08_word2vec_logistic_sif.py
│   ├── 09_word2vec_sif_threshold.py
│   ├── 10_word2vec_logistic_mean_scaled.py
│   ├── 11_word2vec_logistic_tfidf_weighted.py
│   ├── 12_finbert_embedding_logistic.py
│   ├── 13_supplementary_metrics.py      metrics recomputed from saved confusion matrices
│   ├── 14_plot_confusion_matrices.py
│   ├── pilot_small_full/                pipeline development on a 214-filing subset
│   └── historical/                      original frequency-based lexical script (not used for findings)
├── notebooks/                           GPU experiments run on the Great Lakes cluster
│   ├── finbert_embedding_large_lite_run.ipynb
│   ├── finbert_finetuning_exploratory.ipynb
│   └── han_exploratory.ipynb
└── outputs/
    ├── historical/                      aggregate results of the original runs
    │   ├── reports/                     one JSON per model: selected setting, test metrics, confusion matrix
    │   ├── tables/                      dataset statistics, validation grids, top TF-IDF coefficients
    │   └── figures/                     original confusion-matrix figures
    ├── tables/                          supplementary evaluation and coefficient-based lexical tables
    └── figures/                         confusion matrices (TF-IDF, Word2Vec mean, FinBERT fine-tuned) and lexical figures
```

Original aggregate results are stored in `outputs/historical/`; local paths were removed from three Word2Vec training summaries. The scripts do not write to this directory. Supplementary tables and figures are in `outputs/tables/` and `outputs/figures/`.

## Reproducibility

**Environment.** Python 3.10 and the versions in `requirements.txt` match the environment used to verify imports and load the saved TF-IDF model. The exact package versions of the original GPU environments were not recorded.

**Data.** Data, embeddings, and trained models are not included. The document dataset can be rebuilt from the public Hugging Face source with `scripts/01_build_document_dataset.py`. This requires internet access, substantial storage, and processing time. The source dataset remains subject to its own terms.

**Original experiments** (each writes to `outputs/reports`, `outputs/tables`, `models/`, or `data/`):

```bash
pip install -r requirements.txt

python scripts/00_setup_directories.py
python scripts/01_build_document_dataset.py
python scripts/02_dataset_statistics.py
python scripts/03_random_baseline.py
python scripts/04_tfidf_logistic.py
python scripts/05_tfidf_coefficient_analysis.py      # uses the model saved by step 04
python scripts/06_train_word2vec.py --preset base
python scripts/07_word2vec_logistic_mean.py --preset mean_v1
python scripts/08_word2vec_logistic_sif.py
python scripts/09_word2vec_sif_threshold.py          # uses the embeddings saved by step 08
python scripts/10_word2vec_logistic_mean_scaled.py
python scripts/11_word2vec_logistic_tfidf_weighted.py
```

The two alternative Word2Vec settings are run with matching presets (the names differ between the two scripts):

```bash
python scripts/06_train_word2vec.py --preset e10_neg10_lr2e3
python scripts/07_word2vec_logistic_mean.py --preset mean_e10_neg10_lr2e3

python scripts/06_train_word2vec.py --preset vs200_w10_e5_mc5
python scripts/07_word2vec_logistic_mean.py --preset mean_vs200_w10_e5_mc5
```

For the FinBERT and HAN experiments, install the additional GPU dependencies (approximate version bounds) in a suitable GPU environment:

```bash
pip install -r requirements-gpu.txt
python scripts/12_finbert_embedding_logistic.py
```

Run the exploratory notebooks from the `notebooks/` folder on a GPU. Install PyTorch for the appropriate CUDA version if needed.

**Supplementary outputs** (no model fitting; run from the saved results in this repository):

```bash
python scripts/05_tfidf_coefficient_analysis.py --coefficients outputs/tables/tfidf_large_lite_full_feature_coefficients.csv
python scripts/13_supplementary_metrics.py
python scripts/14_plot_confusion_matrices.py
```

`05_tfidf_coefficient_analysis.py` accepts `--model` or `--model-zip` to read the fitted pipeline from another location, and `--output-dir` to redirect its outputs.

**Reproducibility status.** Model results are from the original experiments; supplementary evaluation and lexical outputs were generated from saved results and the fitted TF-IDF model, without retraining. The reorganized training scripts were checked for syntax and imports but have not been rerun on the full dataset. Multithreaded Word2Vec training is not bit-for-bit reproducible. The original SIF class-weight and threshold tuning script and numerical HAN results are unavailable.

## References

* Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
* Arora, S., Liang, Y., & Ma, T. (2017). A simple but tough-to-beat baseline for sentence embeddings. *ICLR*.
* Loukas, L., Fergadiotis, M., Androutsopoulos, I., & Malakasiotis, P. (2021). EDGAR-CORPUS: Billions of tokens make the world go round. *Proceedings of the Third Workshop on Economics and Natural Language Processing*.
* Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv:1301.3781.
* Yang, Z., Yang, D., Dyer, C., He, X., Smola, A., & Hovy, E. (2016). Hierarchical attention networks for document classification. *NAACL-HLT*.
