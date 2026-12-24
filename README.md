# TabGym

Anonymous code for the submission **TabGym: Advancing Few-Shot Tabular Learning with Tabular Language Models**.

![A table, its prompt and the class probabilities that the LLM gives in one forward pass](docs/static/images/method.png)

TabGym is a framework for post-training and evaluation of open-weight LLMs on few-shot tabular
prediction. A table becomes a text prompt that holds the labeled rows and one query row. The model
gives the answer of the query row in one forward pass: class probabilities for classification, and
a distribution over 100 bins for regression.

## Results

Classification Elo against the number of training tables (Qwen3.5-2B) and against model size
(Qwen3.5 models).

![Classification Elo against training tables and model size](docs/static/images/scaling.png)

For regression, the model predicts one of 100 bins of the standardized target, and the prediction
is the expected value of its distribution over the bins.

![Regression with 100 bins of the standardized target](docs/static/images/regression.png)

`results/elo.csv` holds the ratings of each model.

## Layout

```
tabgym/                 the Python package
    post_training/      LoRA post-training: trainer, schedule, the `tabgym` command
    benchmark/          scorers for LLMs and tabular baselines, metrics, Elo fit
    leaderboard/        rating tables and reports
    data/               corpora, few-shot sampling, table descriptions
    prompting/          prompt templates and tokenization
    core/               configs, paths, ids, artifacts, answer targets
configs/
    post_training/      training recipes of the paper, renders of the validation set
    benchmark/          evaluation renders of the paper
figures/                figure scripts
tools/                  writers of configs and corpora, analysis scripts
results/elo.csv         Elo ratings of the paper
docs/static/images/     images of this file
test/                   tests
```

## Install

The project needs Python 3.11 to 3.13. The core install has 14 direct dependencies.

```bash
pip install -e .
```

Each optional group adds the packages of one task. Install only the groups that you use.

| Group | Task | Packages |
|---|---|---|
| `train` | LoRA post-training | `trl`, `accelerate`, `wandb` |
| `score` | Scoring of LLMs | `vllm` |
| `baselines` | Tabular baselines | `catboost`, `lightgbm`, `xgboost`, `optuna`, `tabpfn`, `tabicl`, `sentence-transformers` |
| `corpus` | Selection of training tables from T4 | `nltk`, `xgboost` |
| `figures` | Figure scripts | `matplotlib` |
| `dev` | Tests | `pytest` and the packages that the tests import |

```bash
pip install -e ".[train,score]"
pip install -e ".[dev]" && pytest
```

A baseline scorer imports only the package of its own model. Thus you can install one baseline
package without the others. The scorers of ConTextTab, Kumo, Causilo and RealMLP need the packages
of those models, which are not in the `baselines` group.

`TABGYM_ARTIFACT_ROOT` is the directory for corpora, renders, checkpoints and predictions (default
`~/tabgym-artifacts`). Each config writes its paths with this token, so one config runs on each
machine.

## Build the evaluation corpora

A task is a dataset with one train and test split. Labeled rows come only from the train split, and
query rows come only from the test split.

```bash
python -m tabgym.data.beyondarena_corpus --output results/corpora/beyondarena-core
python -m tabgym.data.evaluation_split --corpus results/corpora/beyondarena-core/manifest.json \
    --output results/corpora/beyondarena-core/split.json \
    --generation-version beyondarena-evaluation-v1

python -m tabgym.data.strable_corpus --output results/corpora/strable-core
python -m tabgym.data.evaluation_split --corpus results/corpora/strable-core/manifest.json \
    --output results/corpora/strable-core/split.json --generation-version strable-evaluation-v1

python -m tabgym.data.multabench_corpus --output results/corpora/multabench-core
python -m tabgym.data.evaluation_split --corpus results/corpora/multabench-core/manifest.json \
    --output results/corpora/multabench-core/split.json --generation-version multabench-evaluation-v1
```

## Render, train and score

The `tabgym` command has one subcommand for each stage (`python -m tabgym` is the same command).

```bash
tabgym materialize --config <render config>      # prompts of a corpus
tabgym train --config <training config>          # LoRA post-training
tabgym evaluate --config <evaluation config>     # score a checkpoint
tabgym aggregate --config <aggregation config>   # metrics for each table
```

`configs/post_training/` holds the training recipes of the paper:

- `*_scale_end_256k_kmix128.json` and `*_kmix128_nested_wsds.json` are the classification recipes
  for each model.
- `*_regression_tail100_kmix128_nested_wsds_bins100_chat.json` are the regression recipes.
- `t4_validation_v2_*.json` are the renders of the validation set.

`configs/benchmark/` holds the evaluation renders (`*_shared*_real_target_*.json`). Each query row
gets several draws of labeled rows, and the prompt names the real target column.

`tools/make_evaluation_job.py` writes the evaluation config of a checkpoint.
`python -m tabgym.benchmark.episode_baselines` scores a tabular baseline on the prompts of a
render, and `python -m tabgym.benchmark.episode_llm` scores an LLM that has no adapter.

## Metrics and ratings

Each task has one metric: ROC AUC for binary classification, log loss for multiclass
classification, and normalized RMSE for regression (`tabgym/benchmark/protocols.py`). The Elo
ratings come from one Bradley-Terry fit over all pairs of models, with one game for each table
(`tabgym/leaderboard/rating_table.py`).

## License

MIT. See `LICENSE`.
