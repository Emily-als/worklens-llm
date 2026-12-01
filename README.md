# WorkLens — Aspect-Based Analysis of Employee Reviews

**WorkLens** is a research project investigating how data augmentation and LLM-generated synthetic reviews affect the robustness of models that classify workplace experiences from employee-written Glassdoor reviews.

> **Project status (December 2026):** Exploratory data analysis, cleaning, dataset splitting, experimental dataset preparation, C2/C3 augmentations, and a small C4 generation pilot are complete. Model training, comparative evaluation, and full-scale synthetic generation are in progress. No model performance claims are made yet.

## 1. Motivation

Employee reviews often describe multiple workplace dimensions simultaneously. For example, an employee may value their compensation but report poor work–life balance or dissatisfaction with management. A single overall sentiment label can obscure these differences.

WorkLens examines whether review text can be used to predict **three workplace dimensions separately**, and whether controlled augmentation can help models handle noisy writing, contradictory or mixed experiences, and companies that were not represented during training.

## 2. Problem statement

**Input:** The text of an employee review, assembled from its headline, pros, and cons where available.

**Output:** Three independent three-class predictions:

| Target | Dataset column | Classes |
| --- | --- | --- |
| Work–life balance | `work_life_balance` | `Low`, `Medium`, `High` |
| Compensation and benefits | `compensation_benefits` | `Low`, `Medium`, `High` |
| Senior management | `senior_management` | `Low`, `Medium`, `High` |

**Illustrative input (written for documentation, not copied from the dataset):**

```text
Headline: Supportive colleagues, demanding hours
Pros: The team is friendly and compensation is competitive.
Cons: Late evenings are common and management communication is inconsistent.
```

The expected system output is a set of three aspect labels; the example above is **not** a model prediction or a ground-truth labeled record.

The central research question is whether training-data augmentation and label-conditioned synthetic review generation can improve classification performance and robustness compared with training on real reviews alone.

## 3. Pipeline and visual abstract

```text
Glassdoor review dataset
          |
          v
EDA -> cleaning -> text reconstruction -> label preparation
          |
          v
Duplicate removal -> company-aware holdout -> train/validation/test splits
          |
          v
Stratified experimental subsets + augmentation conditions C1–C5
          |
          v
Aspect classification models (three 3-class targets)
          |
          v
Evaluation on T1 clean / T2 noisy / T3 mixed / T4 unseen-company reviews
          |
          v
Per-aspect and aggregate metrics, error analysis, and conclusions
```

**Planned improvement:** Add a polished visual abstract in `visuals/visual_abstract.png` and a pipeline diagram in `visuals/pipeline.png` for the final submission.

## 4. Dataset

### Source and attributes

- **Source:** [`lallantop/glassdoor`](https://huggingface.co/datasets/lallantop/glassdoor) on Hugging Face, loaded using `datasets.load_dataset`.
- **Original size:** 838,566 records, 18 original columns, representing 428 companies.
- **Usable rows after selecting valid aspect ratings:** 679,549.
- **Cleaned, deduplicated data:** 650,920 records.
- **Labels:** `Low`, `Medium`, `High` for each of the three targets.
- **Text:** Constructed from available review fields with `Headline:`, `Pros:`, and `Cons:` sections.
- **Mixed reviews:** Reviews with different labels across the three aspects; 146,786 such reviews in the deduplicated data (approximately 22.55%).

**Dataset licensing:** Verify the current upstream dataset license and any source-platform restrictions before redistributing individual reviews. Full raw and processed datasets are **not** committed to this repository.

### Data splits

The preprocessing notebook holds out a set of entire companies for the unseen-company evaluation, then splits reviews from the remaining companies into train, validation, and test partitions using a fixed seed and stratification by the joint aspect-label combination.

| Partition | Rows | Purpose |
| --- | ---: | --- |
| Train | 387,057 | Source for training samples and augmentations |
| Validation | 82,941 | Source for validation sampling |
| Test | 82,941 | Source for clean held-out testing |
| Unseen companies | 97,981 | Test generalization to 64 held-out companies |

The large processed partitions are stored as Parquet files on the collaborators' shared Google Drive; notebook `02_data_preprocessing.ipynb` contains their construction and export logic.

### Experimental JSONL datasets

Notebook `03_experiment_data_preparation.ipynb` creates and validates the following smaller, stratified JSONL datasets:

| File | Rows | Role |
| --- | ---: | --- |
| `train.jsonl` | 20,000 | Real training set, C1 |
| `train_10k.jsonl` | 10,000 | Nested training subset |
| `train_2k.jsonl` | 2,000 | Low-resource baseline |
| `val.jsonl` | 2,000 | Validation |
| `T1.jsonl` | 2,000 | Clean held-out test |
| `T2.jsonl` | 2,000 | Combined text-noise test |
| `T2_typo.jsonl` | 2,000 | Typographical-noise test |
| `T2_punct.jsonl` | 2,000 | Punctuation-noise test |
| `T3.jsonl` | 449 | Mixed-aspect review subset of T1 |
| `T4.jsonl` | 2,000 | Held-out-company test |
| `aug_noise.jsonl` | 10,000 | C2 training augmentation |
| `aug_noise_1k.jsonl` | 1,000 | C2 low-resource augmentation |
| `aug_oversample_mixed.jsonl` | 10,000 | C3 training augmentation |
| `aug_oversample_mixed_1k.jsonl` | 1,000 | C3 low-resource augmentation |

The low-resource augmentation files are alternatives for smaller experiments, **not additional disjoint samples** to append to the full-scale sets. Also, `T3` is part of `T1`, and the noisy `T2` variants are derived from `T1` rather than independent evaluation examples.

The JSONL schema is:

```text
id, company, text, work_life_balance, compensation_benefits, senior_management
```

Augmented records additionally contain `source_id`, identifying the originating training review. A summary of training sizes and mixed-review proportions is exported as `training_summary.csv`.

### Data access

For current project collaborators, the files are available in the shared Google Drive folder:

```text
LLM Project/
└── DATASETS/
    ├── REAL/Glassdoor/v1/             # Cleaned Parquet partitions
    ├── EXPERIMENTS/v1/                # Training, augmentation, and test JSONL files
    └── SYNTHETIC/pilot/              # C4 proof-of-concept output
```

The notebooks currently use Google Colab and a mounted Drive path such as `/content/drive/MyDrive/LLM Project/`. The exact path can differ for collaborators using a shared-folder shortcut. External reproducibility instructions and appropriately licensed sample data are **to be added** before final submission.

## 5. Data augmentation and synthetic generation

WorkLens separates **text transformations/oversampling** from **new text generated by an LLM**.

| Condition | Method | Current status |
| --- | --- | --- |
| **C1 — Real only** | Train on sampled real reviews | Prepared |
| **C2 — Noise augmentation** | Transform existing training reviews using typographical and punctuation noise; preserve their source labels | 10,000 full-scale + 1,000 low-resource examples prepared |
| **C3 — Mixed-review oversampling** | Resample training reviews whose three aspect labels are not identical | 10,000 full-scale + 1,000 low-resource examples prepared |
| **C4 — Synthetic reviews** | Generate new label-conditioned review text using a local LLM | Five-review pilot generated; not yet validated for training |
| **C5 — Mixed rewrites** | Planned generation/rewriting focused on mixed-aspect examples | Not yet implemented |

**Important interpretation:** C3 oversamples existing data; it does not create 10,000 independent new reviews. C2 creates modified versions of real reviews rather than entirely new LLM-authored content.

### C4 pilot configuration

The pilot in [`notebooks/04_synthetic_data.ipynb`](notebooks/04_synthetic_data.ipynb) uses:

- **Model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Inference:** vLLM on a Tesla T4 GPU, using float16
- **Selected settings:** `temperature=0.8`, `top_p=0.9`, `max_tokens=400`, `seed=42`, `max_model_len=2048`
- **Controls:** Target labels for the three aspects, with real reviews supplied as style references
- **Output:** Five generated review records, stored in `DATASETS/SYNTHETIC/pilot/c4_pilot_5_reviews.json`

The pilot demonstrated successful local generation but revealed a potential **label–text contradiction**: one review describing difficult hours was assigned a high work–life balance target. This motivates explicit quality validation before scaling. The DataDreamer package was installed and checked, but the saved pilot generation itself used **vLLM directly**, not a DataDreamer generation pipeline.

## 6. Modeling and training

**In progress.** The training/evaluation part of the project is being developed separately from the data-preparation work.

A first reproducible baseline can train **one three-class text classifier per aspect** using the review `text` only. The initial comparison should hold the model, preprocessing, tuning procedure, and evaluation sets constant while varying the training condition (C1 vs. C2/C3).

For full model documentation, this section will be updated with the selected architecture, checkpoint/version, tokenizer, hyperparameters, epochs, learning rate, batch size, random seeds, compute environment, and exact training commands. No architecture or model result is claimed as finalized here.

## 7. Evaluation design

| Evaluation set | Research question |
| --- | --- |
| **T1 — Clean** | How accurately does the classifier predict the three aspects on held-out real reviews? |
| **T2 — Noisy** | How robust is it to spelling and punctuation perturbations? |
| **T3 — Mixed** | Does it correctly distinguish positive and negative aspects within the same review? |
| **T4 — Unseen companies** | Does it generalize to reviews from companies not seen during training? |

**Planned primary metrics:** Macro-F1 for each aspect and the unweighted mean across aspects. Secondary reporting may include accuracy, per-class precision/recall, confusion matrices, and qualitative error examples.

Validation data should be used for model selection; T1–T4 should remain untouched during tuning. Because C2/C3 add training entries beyond C1, comparisons must disclose the increased sample count and potential effects of repeated examples. The experiments should avoid leakage via `source_id` or overlapping reviews.

### Results

**Pending first trained-model runs.** This section will contain tables linked to actual metrics and prediction files. Placeholder values are intentionally omitted to avoid implying that the models have already been evaluated.

## 8. Repository structure

```text
worklens-llm/
├── README.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_experiment_data_preparation.ipynb
│   └── 04_synthetic_data.ipynb
└── slides/
    ├── README.md
    └── ...                         # Proposal and later milestone presentations
```

The structure above shows the **verified notebook locations** and slides folder without assuming presentation filenames. Additional folders (such as `src/`, `configs/`, `results/`, `visuals/`, `tests/`) will be added when they contain actual project artifacts.

## 9. Getting started and reproducibility

1. Open the repository's notebooks in Google Colab.
2. Run [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) to inspect the source dataset.
3. Run [`notebooks/02_data_preprocessing.ipynb`](notebooks/02_data_preprocessing.ipynb) to clean and split data. Ensure the shared Drive folder exists and is mounted before export.
4. Run [`notebooks/03_experiment_data_preparation.ipynb`](notebooks/03_experiment_data_preparation.ipynb) to generate evaluation and augmentation JSONL files from the Parquet splits.
5. Run [`notebooks/04_synthetic_data.ipynb`](notebooks/04_synthetic_data.ipynb) **only in a GPU-enabled Colab runtime** for the experimental C4 pilot; this notebook has separate Python environments for DataDreamer and vLLM.

### Environment notes

- The preparation notebooks are Python-based and use libraries including `pandas`, `numpy`, Hugging Face `datasets`, `scikit-learn`, and Parquet support.
- The synthetic pilot was tested in Colab using Python 3.11 and a Tesla T4 GPU.
- In the pilot, one isolated environment used `datadreamer.dev==0.46.0`, `datasets==3.2.0`, `pyarrow==17.0.0`, and `numpy==1.26.4`; another environment used `vllm==0.34.0`.
- These are **partial, notebook-specific environment notes**, not a complete lockfile for the whole repository.

**Before final submission:** Add tested `requirements.txt` / `environment.yml`, installation and model-training commands, data access suitable for external reviewers, sample inputs and outputs, a `.env.example` if environment variables are introduced, and a clean-run verification procedure. Never commit API keys, access tokens, or restricted data.

## 10. Team contributions

This is a two-person collaboration. The responsibilities currently include:

| Workstream | Contribution status |
| --- | --- |
| Data exploration, cleaning, split preparation, augmentation datasets, synthetic pilot | Implemented in notebooks 01–04 |
| Model choice, training, comparison experiments, and evaluation | In progress |

**To complete:** Add both team members' preferred names and GitHub handles, and confirm the final division of work. Both members should be able to explain the full system.

## 11. Limitations and next steps

- Aspect labels are derived from review rating fields; textual evidence can be ambiguous or contradictory.
- Generated text may not match the requested label combination; validation is required before it is used for training.
- Oversampling can create repeated training examples and does not add independent observations.
- Reviews can vary across companies, writing styles, and time periods; unseen-company evaluation is therefore important.
- The currently shared dataset paths assume collaborator access to Google Drive; external reproduction needs a documented alternative.
- Dataset rights and redistribution permissions must be confirmed.
- Full model and metric results will be added only after verified experimental runs.

**Next milestones:** Run baseline and C2/C3 comparisons; inspect errors on T1–T4; develop C4 quality filters and, if justified, scale generation; report validated results with exact training configurations; add the visual abstract, reproducibility files, and final presentation artifacts.

## 12. Submission guidance

Repository organization and documentation follow the course's [GitHub submission guide](https://www.apartsin.com/teaching/guides/github-submission.html). This README is a **working draft**; its pending items are tracked explicitly rather than represented as completed deliverables.
