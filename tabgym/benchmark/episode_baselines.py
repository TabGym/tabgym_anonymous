#!/usr/bin/env python
"""Run non-LLM baselines on the same few-shot episodes the LLM is scored on.

A full-data baseline number is not comparable to a few-shot LLM number: the
committed TabArena result CSVs, for instance, fit on 10k training rows, while an
episode gives the model K labelled rows. Comparing them would flatter whichever
model saw more data.

This consumes a materialized episode corpus and, for every episode, fits the
baseline on exactly that episode's support rows and predicts exactly that
episode's query row. Support and query identities come from the frozen source
episodes, so the baseline and the language model are scored on identical data,
episode for episode.

Predictions are written in the same checksummed schema the LLM evaluation uses,
so both go through the existing aggregation stage rather than a parallel one.
"""

from __future__ import annotations

from tabgym.core.artifacts import list_shards, open_shard_text

import argparse
import functools
import glob
import json
import os
import re
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from tabgym.benchmark.episode_tracking import EpisodeTracker, add_tracking_arguments
from tabgym.core.finished_index import finished_header, stub_payload

warnings.filterwarnings("ignore")

PREPROCESSING_VERSION = "support-only-numeric-v2"
#: The numbers-masked arm's contract. A baseline reads the feature frame rather
#: than the prompt, so it joins that arm by having its numeric cells cleared at
#: the data level instead of by a re-render. The two arms differ only in the
#: features they are shown, which no other recorded field would distinguish, so
#: they carry different preprocessing contracts: a plain artifact can then never
#: be resumed into, or mistaken for, a masked cell.
MASKED_PREPROCESSING_VERSION = "support-only-numeric-masked-v1"
#: The text-masked arm's contract, by the same argument: the frame a baseline
#: reads differs from the plain one in nothing a recorded field would show.
TEXT_MASKED_PREPROCESSING_VERSION = "support-only-text-masked-v1"
#: The realized-support contract. The renderer drops trailing demonstrations to
#: keep a prompt inside its token budget, so on a wide table the language model
#: sees fewer support rows than the source episode lists. A baseline scored under
#: this contract fits on exactly the rows the rendered prompt kept, the first
#: ``realized_support_count`` of the episode's support, so both sides of every
#: game see the same data. The rows it fits on differ from the full-support run
#: in nothing a recorded field would show, hence a contract of its own.
REALIZED_SUPPORT_PREPROCESSING_VERSION = "support-only-numeric-realized-v1"
#: The error a realized-support baseline records for an episode whose prompt
#: kept no demonstration at all: there is nothing to fit.
NO_REALIZED_SUPPORT_MESSAGE = "NoRealizedSupport: the rendered prompt kept no support row"
#: The full-dataset contract: instead of an episode's support rows, the model
#: fits on the task's whole train split (up to ``FULL_TRAIN_MAX_ROWS`` of it, a
#: fixed-seed sample) and predicts the episode's query row. It is the reference
#: for what the same query rows score when data is not the limit, so it is a
#: model of its own in every fit, never a few-shot baseline.
FULL_TRAIN_PREPROCESSING_VERSION = "full-train-numeric-v1"
#: The full-dataset reference fitted on the task's whole upstream train split
#: (the corpus's full-train sidecar) rather than on the 1,024-row train pool
#: the few-shot episodes draw from. Query rows are the same pool rows.
FULL_TRAIN_SPLIT_PREPROCESSING_VERSION = "full-train-split-v1"
FULL_TRAIN_PREPROCESSING_VERSIONS = (FULL_TRAIN_PREPROCESSING_VERSION,
                                     FULL_TRAIN_SPLIT_PREPROCESSING_VERSION)
FULL_TRAIN_MAX_ROWS = 10_000
FULL_TRAIN_SEED = 20260926


def preprocessing_version(mask_numeric_features: bool, mask_text_features: bool = False,
                          realized_support: bool = False, full_train: bool = False,
                          full_train_split: bool = False) -> str:
    if full_train_split and not full_train:
        raise ValueError("full_train_split is a mode of the full-dataset reference")
    if full_train:
        if mask_numeric_features or mask_text_features or realized_support:
            raise ValueError("the full-dataset reference is scored on the plain arm only")
        return FULL_TRAIN_SPLIT_PREPROCESSING_VERSION if full_train_split else FULL_TRAIN_PREPROCESSING_VERSION
    if mask_numeric_features and mask_text_features:
        # Nothing but the booleans would be left, and no arm asks for that.
        raise ValueError("the numeric and text masks are separate arms; pass one")
    if realized_support:
        if mask_numeric_features or mask_text_features:
            raise ValueError("realized support is scored on the plain arm only")
        return REALIZED_SUPPORT_PREPROCESSING_VERSION
    if mask_numeric_features:
        return MASKED_PREPROCESSING_VERSION
    if mask_text_features:
        return TEXT_MASKED_PREPROCESSING_VERSION
    return PREPROCESSING_VERSION


def mask_numeric_features(table):
    """A copy of `table` with every numeric feature cell cleared.

    The rule is the renderer's: a cell whose canonical type is integer or number
    is the cell the masked prompt prints as its numeric token, so the language
    model and the baselines lose exactly the same values. Booleans, text,
    categories, already-missing cells and the target are untouched, and the
    frame keeps its shape, so the baseline sees the same columns in the same
    order the masked prompt still lists.

    A cleared cell reaches the encoder as missing: a fully numeric column
    becomes a constant and carries no information, and a mixed column's cleared
    cells become one shared category, which is what the prompt's mask token is.
    """

    import dataclasses

    import pandas as pd

    from tabgym.data.tables import canonical_cell

    features = table.features.copy()
    for column in features.columns:
        series = features[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        if pd.api.types.is_numeric_dtype(series.dtype):
            # Fast path: every non-missing cell of a numeric column is numeric.
            features[column] = pd.Series(pd.NA, index=series.index, dtype="Float64").astype(float)
            continue
        numeric = series.map(lambda value: canonical_cell(value)["type"] in {"integer", "number"})
        if numeric.any():
            features.loc[numeric.to_numpy(), column] = None
    return dataclasses.replace(table, features=features)


def mask_text_features(table):
    """A copy of `table` with every string feature cell cleared.

    The mirror of `mask_numeric_features`, on the renderer's rule for the other
    channel: a cell whose canonical type is neither numeric, boolean, missing
    nor non-finite is the cell the masked prompt prints as its text token, so
    the language model and the baselines lose exactly the same values. Numbers,
    booleans, already-missing cells and the target are untouched, and the frame
    keeps its shape.

    A cleared cell reaches the encoder as missing, so a wholly textual column
    becomes a constant and a mixed column's cleared cells become one shared
    category, which is what the prompt's mask token is.
    """

    import dataclasses

    import pandas as pd

    from tabgym.data.tables import canonical_cell

    features = table.features.copy()
    for column in features.columns:
        series = features[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        if pd.api.types.is_numeric_dtype(series.dtype):
            # No non-missing cell of a numeric column renders as text.
            continue
        textual = series.map(
            lambda value: canonical_cell(value)["type"]
            not in {"missing", "boolean", "integer", "number", "non_finite"}
        )
        if textual.any():
            features.loc[textual.to_numpy(), column] = None
    return dataclasses.replace(table, features=features)

#: Every fitted baseline reads its own native input, never the ordinal codes
#: `encode_support_query` used to hand all of them. The neural models take the
#: raw frame (`RAW_FRAME_MODELS`): TabPFN with `object` string columns as
#: pandas `string` and TRANSFORM_TEXT on, so a free-text column becomes its
#: tf-idf features; TabFM, TabICL and ConTextTab with the frame as is, since
#: each detects text, dates and categories itself (ConTextTab embeds cell text
#: with its sentence encoder). The GBDTs (`CATEGORICAL_MODELS`) take pandas
#: categoricals whose vocabulary is fitted on the support rows alone. Each
#: model's execution version names its input, so no partial, cache entry or
#: reused full-support row scored on the encoded frame enters a raw-frame cell;
#: the pre-raw-frame values stay in ENCODED_EXECUTION_VERSIONS (None for the
#: GBDTs, which recorded no execution version before).
TABPFN_RAW_FRAME_SUFFIX = "-raw-frame-text-v1"
RAW_FRAME_SUFFIX = "-raw-frame-v1"
ENCODED_TABPFN_EXECUTION_VERSIONS = {
    "tabpfnv2p5": "gpu-in-memory-model-specs-v2",
    "tabpfnv3": "tabpfn-8.5.0-v3-gpu-in-memory-model-specs-v1",
    "tabpfnv3p5": "tabpfn-2d94d790-v3.5-20260909-safetensors-gpu-in-memory-model-specs-v1",
}
ENCODED_EXECUTION_VERSIONS: dict[str, str | None] = {
    **ENCODED_TABPFN_EXECUTION_VERSIONS,
    "tabfm": "tabfm-v1.0.1-d8678b6-pytorch-default-ensemble-v1",
    "icl": "gpu-in-memory-checkpoint-classification-only-v3",
    "ctx": "sap-rpt-oss-1.0.1-v1.1.2-2025-11-04-base-gpu-in-memory-context8192-v1",
    "xgb": None,
    "light": None,
    "cat": None,
}
#: TabPFN v3.5's defaults already turn datetime columns into calendar features;
#: v2.5's and v3's refuse such a column unless TRANSFORM_DATES is set. With it
#: set for all three, v2.5 and v3 compute something new and carry their own
#: suffix, while v3.5 computes exactly what it did and keeps its version.
TABPFN_RAW_FRAME_DATES_SUFFIX = "-raw-frame-text-dates-v1"
#: The raw-frame contracts as scored before the text embeddings: TabPFN's own
#: text transform (character n-gram tf-idf, SVD to 30 components, and only on
#: a column with more than 30 distinct fit values, so never on a k<=30
#: support). The loader still reads a cell holding one while it is rescored.
TABPFN_RAW_FRAME_EXECUTION_VERSIONS = {
    "tabpfnv2p5": ENCODED_TABPFN_EXECUTION_VERSIONS["tabpfnv2p5"] + TABPFN_RAW_FRAME_DATES_SUFFIX,
    "tabpfnv3": ENCODED_TABPFN_EXECUTION_VERSIONS["tabpfnv3"] + TABPFN_RAW_FRAME_DATES_SUFFIX,
    "tabpfnv3p5": ENCODED_TABPFN_EXECUTION_VERSIONS["tabpfnv3p5"] + TABPFN_RAW_FRAME_SUFFIX,
}
#: Text reaches every fitted baseline but ConTextTab as sentence embeddings,
#: the featurization of MulTaBench's own baselines (upstream
#: `multabench/baselines/preprocessing/text_embeddings.py`, which
#: `do_benchmark.py`'s baselines share): each cell of a text column is
#: embedded by `intfloat/e5-small-v2` as `passage: <column>: <value>` (mean
#: pooled, L2-normalised, 384 dims; a missing cell is the string "nan", as
#: upstream's `astype(str)` renders it), and the column is replaced by a PCA
#: of those embeddings fitted on the fit rows with `random_state=SEED`, to at
#: most TEXT_PCA_COMPONENTS components. A column is text by upstream's rule,
#: read over the whole table column rather than the fit rows (so a k=4
#: support sees its text as text): string cells, at least TEXT_MIN_UNIQUE
#: distinct values or a distinct ratio of at least TEXT_MIN_UNIQUE_RATIO, and
#: neither numbers nor dates, which each model keeps handling itself. The
#: other columns are unchanged. ConTextTab embeds cell text with its own
#: sentence encoder and keeps the raw frame.
TEXT_EMBEDDING_MODEL = "intfloat/e5-small-v2"
TEXT_EMBEDDING_DIM = 384
TEXT_MIN_UNIQUE = 100
TEXT_MIN_UNIQUE_RATIO = 0.8
#: Below this many distinct strings a column is a categorical whatever its
#: ratio; the ratio rule was written for whole datasets, not a 3-row frame.
TEXT_MIN_DISTINCT = 10
TEXT_PCA_COMPONENTS = 30
TEXT_PASSAGE_PREFIX = "passage: "
TEXT_MISSING = "nan"
TEXT_EMBEDDING_SUFFIX = "-e5-small-v2-pca30-v1"
#: An image column reaches the same models as DINOv3 features, as upstream's
#: `multabench/baselines/preprocessing/image_embeddings.py` does: the CLS token
#: of the last hidden state of `DINOV3_SMALL`, a StandardScaler and a PCA fitted
#: on the fit rows with `random_state=SEED`, to at most IMAGE_PCA_COMPONENTS
#: components. `tabgym/data/image_embeddings.py` encodes the images once into the
#: corpus; the baselines read that file and load no encoder. A cell of a corpus
#: with image columns records the text contract plus IMAGE_EMBEDDING_SUFFIX, and
#: the encoder revision as `image_embedding_revision`.
IMAGE_PCA_COMPONENTS = 30
IMAGE_EMBEDDING_SUFFIX = "-dinov3-vits16-pca30-v1"
TABPFN_EXECUTION_VERSION = TABPFN_RAW_FRAME_EXECUTION_VERSIONS["tabpfnv2p5"] + TEXT_EMBEDDING_SUFFIX
TABPFNV3_EXECUTION_VERSION = TABPFN_RAW_FRAME_EXECUTION_VERSIONS["tabpfnv3"] + TEXT_EMBEDDING_SUFFIX
TABPFNV35_EXECUTION_VERSION = TABPFN_RAW_FRAME_EXECUTION_VERSIONS["tabpfnv3p5"] + TEXT_EMBEDDING_SUFFIX
#: RoFE (Qiao et al., 2026, arXiv:2611.31049, code github.com/yihao-qiao/RoFE).
#: The model reads the same raw frame as its base TabPFN, but each text column
#: becomes the e5 PCA scores of RoFE: a PCA fitted on the support rows, no
#: whitening, width min(ROFE_MAX_WIDTH, n - 1, 384). The scores are multiplied
#: by a Haar random rotation (QR of a Gaussian matrix, signs of the diagonal
#: fixed). The model runs one time for each of ROFE_ROTATIONS rotations and
#: gives the mean of their probabilities (classification) or predictions
#: (regression). A table with no text column needs no rotation, so it gets one
#: pass, which is the base model's prediction. Each text column of an episode
#: gets its own rotations, seeded by the episode seed, the column and the pass.
ROFE_ROTATIONS = 4
ROFE_MAX_WIDTH = 256
ROFE_SEED_STREAM = 9100
ROFE_MODELS = {"tabpfnv3p5-rofe": "tabpfnv3p5"}
TABPFNV35_ROFE_EXECUTION_VERSION = (
    TABPFN_RAW_FRAME_EXECUTION_VERSIONS["tabpfnv3p5"]
    + f"-e5-small-v2-rofe-pca{ROFE_MAX_WIDTH}-haar{ROFE_ROTATIONS}-v1"
)
TABPFN_MODELS = frozenset(ENCODED_TABPFN_EXECUTION_VERSIONS)
TABPFN_INFERENCE_CONFIG = {"TRANSFORM_TEXT": True, "TRANSFORM_DATES": True}
#: TabFM's categorical encoder keeps a level only when it appears at least
#: `min_cat_frequency` (default 2) times, so on a few-row support every string
#: column collapses to "unknown" and is then dropped as constant; a table of
#: string columns is left with no feature and the fit fails. The few-shot fits
#: keep every observed level (threshold 1), as the GBDT leaf sizes are relaxed.
TABFM_MIN_CAT_FREQUENCY = 1
TABFM_RAW_FRAME_EXECUTION_VERSION = ENCODED_EXECUTION_VERSIONS["tabfm"] + "-raw-frame-mincat1-v1"
TABFM_EXECUTION_VERSION = TABFM_RAW_FRAME_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
#: TabICL's own encoder drops a column that is neither numeric nor text (a date,
#: a bool) and its imputer one whose support cells are all missing, and its
#: missing-query-cell mask is then indexed against the shorter column list and
#: raises; a pandas `category` column crashes its ordinal encoder. The frame it
#: gets (`tabicl_frame`) makes those columns numeric, text or absent up front.
TABICL_RAW_FRAME_SUFFIX = "-raw-frame-v2"
TABICL_RAW_FRAME_EXECUTION_VERSION = ENCODED_EXECUTION_VERSIONS["icl"] + TABICL_RAW_FRAME_SUFFIX
TABICL_EXECUTION_VERSION = TABICL_RAW_FRAME_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
#: TabICL regression: `TabICLRegressor` of tabicl 2.1.1 with its default
#: checkpoint and settings, on the same frame as the classifier. The predict
#: call gives the mean of the predicted distribution. The cell keeps the
#: classifier contract above, so the finished classification rows stay valid.
#: Each regression row records this value in its own field.
TABICL_REGRESSOR_CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"
TABICL_REGRESSION_EXECUTION_FIELD = "tabicl_regression_execution_version"
TABICL_REGRESSION_EXECUTION_VERSION = (
    f"tabicl-2.1.1-{TABICL_REGRESSOR_CHECKPOINT.removesuffix('.ckpt')}-mean-gpu-in-memory"
    + TABICL_RAW_FRAME_SUFFIX + TEXT_EMBEDDING_SUFFIX
)
CONTEXTTAB_EXECUTION_VERSION = ENCODED_EXECUTION_VERSIONS["ctx"] + RAW_FRAME_SUFFIX
#: Kumo Tabular (`nvidia/Kumo-Tabular`, revision v1.0.1, package
#: `structured-data-models` 0.2.1, size "large", 8 estimators per fit). Its
#: encoder reads numbers and categories only, so it gets the TabICL frame: the
#: e5 features for a text column, a number for a date or a bool, and `object`
#: strings as categories. Its classification head takes at most 10 classes,
#: which is the class cap of every suite.
KUMO_SIZE = "large"
KUMO_NUM_ESTIMATORS = 8
KUMO_WEIGHTS_REVISION = "v1.0.1"
KUMO_ENCODED_EXECUTION_VERSION = f"kumo-tabular-{KUMO_WEIGHTS_REVISION}-sdm0.2.1-large-8est-gpu-in-memory-v1"
ENCODED_EXECUTION_VERSIONS["kumo"] = KUMO_ENCODED_EXECUTION_VERSION
KUMO_RAW_FRAME_EXECUTION_VERSION = KUMO_ENCODED_EXECUTION_VERSION + TABICL_RAW_FRAME_SUFFIX
KUMO_EXECUTION_VERSION = KUMO_RAW_FRAME_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
#: Causilo 1.5 (Nums AI, package `causilo` 1.5.1, weights `nums-ai/causilo-1.5`
#: at the revision that the package pins) in its default mode: 4 ensemble
#: members for classification and 8 for regression, all support rows as
#: context, no KV cache. The regressor predicts the mean. Its encoder takes
#: numbers and categories and refuses a date column, so it gets the TabICL
#: frame with the e5 features for a text column, as Kumo Tabular does. It
#: needs torch>=2.13 and runs in its own environment.
CAUSILO_PACKAGE_VERSION = "1.5.1"
CAUSILO_WEIGHTS_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
CAUSILO_EXECUTION_VERSION = (
    f"causilo-{CAUSILO_PACKAGE_VERSION}-v1.5-{CAUSILO_WEIGHTS_REVISION[:8]}-default-mean-v1"
    + TABICL_RAW_FRAME_SUFFIX + TEXT_EMBEDDING_SUFFIX
)
#: LimiX-2 (Stable AI, package `ldm-limix` 2.0.0, weights `stable-ai/LimiX-2-1016`
#: at LIMIX2_WEIGHTS_REVISION, 400M parameters) with its default inference
#: configs without retrieval. The weights have a non-commercial licence. It needs
#: Python 3.12 and scikit-learn below 1.8, and runs in its own environment. The
#: predictor takes its seed when it loads, so every episode has the seed 0.
#: `limix2` reads the TabICL frame with the e5 features for a text column, as
#: Causilo does. `limix2-raw` reads the same frame with each text column as
#: strings, which the preprocessing of LimiX encodes itself.
LIMIX2_PACKAGE_VERSION = "2.0.0"
LIMIX2_WEIGHTS_REPO = "stable-ai/LimiX-2-1016"
LIMIX2_WEIGHTS_FILE = "LimiX-2-1016.ckpt"
LIMIX2_WEIGHTS_REVISION = "276f3d3266d2c7b360ddecb04ada1552c6f15b4e"
LIMIX2_CONFIGS = {"classification": "cls_default_noretrieval_v2.json", "regression": "reg_default_noretrieval_v2.json"}
LIMIX2_RAW_FRAME_EXECUTION_VERSION = (
    f"ldm-limix-{LIMIX2_PACKAGE_VERSION}-limix-2-1016-{LIMIX2_WEIGHTS_REVISION[:8]}-noretrieval-v2-seed0-v1"
    + TABICL_RAW_FRAME_SUFFIX
)
LIMIX2_EXECUTION_VERSION = LIMIX2_RAW_FRAME_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
LIMIX2_RAW_TEXT_EXECUTION_VERSION = LIMIX2_RAW_FRAME_EXECUTION_VERSION + "-raw-text-v1"
#: The models that read each text column as strings, with the model they fit.
RAW_TEXT_MODELS = {"limix2-raw": "limix2"}
#: Causilo 1.5 with the RoFE text features (`causilo-rofe`): the input of
#: `causilo` with the rotated e5 PCA scores of RoFE in place of the e5 features,
#: and the mean over ROFE_ROTATIONS passes, as `tabpfnv3p5-rofe` does.
ROFE_MODELS["causilo-rofe"] = "causilo"
CAUSILO_ROFE_EXECUTION_VERSION = (
    CAUSILO_EXECUTION_VERSION.removesuffix(TEXT_EMBEDDING_SUFFIX)
    + f"-e5-small-v2-rofe-pca{ROFE_MAX_WIDTH}-haar{ROFE_ROTATIONS}-v1"
)
#: Causilo 1.5 with the text features of the two strongest encodings of the
#: MulTaBench board.
#: `causilo-tile` reads the `TILEFeatures` frame (`tabgym/benchmark/tile_features.py`)
#: in place of the e5 features; the episode drops the target-encoding columns
#: if that part of TILE fails on its support. `causilo-case` reads the
#: `causilo` input plus 32 PCA components of the CASE row embeddings
#: (`tabgym/benchmark/case_features.py`). Both read only the caches of the GPU
#: stages (`TABGYM_TILE_CACHE`, `TABGYM_CASE_CACHE`).
TEXT_INTERFACE_MODELS = {"causilo-tile": "causilo", "causilo-case": "causilo"}
CAUSILO_TILE_EXECUTION_VERSION = (CAUSILO_EXECUTION_VERSION.removesuffix(TEXT_EMBEDDING_SUFFIX)
                                  + "-tile-85f3c6b-llama3.1-8b-d04e592b-l14-te-drop-v1")
#: `causilo-case` runs MulTaBench's own Causilo 1.5 and its preprocessing
#: (`tabgym/benchmark/upstream_causilo.py`) on the raw columns plus the CASE
#: columns, so that it matches the leaderboard entry `Causilo 1.5 (CASE)`.
CAUSILO_CASE_EXECUTION_VERSION = (f"causilo-{CAUSILO_PACKAGE_VERSION}-multabench-404f996-upstream-preprocessing"
                                  "-textpca-cap-case-f0bbd5a-bf2775b4-crossfit-pca32-v4")
#: Kumo-Labs TLP (`tabgym/benchmark/kumo_tlp.py`): Kumo Tabular in front of
#: Nemotron 3 Nano 4B, with the real-target schema card of each task as its
#: text. Classification with at most 8 classes; it runs in its own venv.
from tabgym.benchmark.kumo_tlp import KUMO_TLP_EXECUTION_VERSION  # noqa: E402
XGB_CATEGORICAL_EXECUTION_VERSION = "xgboost-native-categorical-v1"
LIGHTGBM_CATEGORICAL_EXECUTION_VERSION = "lightgbm-native-categorical-v1"
CATBOOST_CATEGORICAL_EXECUTION_VERSION = "catboost-native-categorical-v1"
XGB_EXECUTION_VERSION = XGB_CATEGORICAL_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
LIGHTGBM_EXECUTION_VERSION = LIGHTGBM_CATEGORICAL_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
CATBOOST_EXECUTION_VERSION = CATBOOST_CATEGORICAL_EXECUTION_VERSION + TEXT_EMBEDDING_SUFFIX
#: The models that take the embeddings, and the execution version each wrote
#: before them (the loader reads such a cell until it is rescored).
#: Logistic regression reads the GBDT frame as one-hot categories and
#: standardized numbers (`linear_frame`), fitted on the support rows alone, with
#: scikit-learn's default L2 penalty (C=1). It is classification only.
LOGREG_EXECUTION_VERSION = "sklearn-logreg-l2-c1-onehot-standardized-v1" + TEXT_EMBEDDING_SUFFIX
#: RealMLP (`realmlp`) is the MLP baseline of MulTaBench (Arazi et al., 2026):
#: pytabkit's RealMLP-TD with its default settings, label smoothing off, and
#: the validation metric cross-entropy (binary) or 1 - one-vs-rest AUC
#: (multiclass). pytabkit holds out its default validation fraction of the
#: support rows for early stopping. It reads the GBDT frame with each numeric
#: column filled with its support median (`median_filled_frame`).
REALMLP_EXECUTION_VERSION = "pytabkit-1.8.0-realmlp-td-nols-median-fill-v1" + TEXT_EMBEDDING_SUFFIX
TEXT_EMBEDDED_MODELS = frozenset({*ENCODED_TABPFN_EXECUTION_VERSIONS, "tabfm", "icl", "kumo", "causilo", "limix2", "xgb",
                                  "light", "cat", "logreg", "realmlp"})
PRE_EMBEDDING_EXECUTION_VERSIONS = {
    **TABPFN_RAW_FRAME_EXECUTION_VERSIONS,
    "tabfm": TABFM_RAW_FRAME_EXECUTION_VERSION,
    "icl": TABICL_RAW_FRAME_EXECUTION_VERSION,
    "kumo": KUMO_RAW_FRAME_EXECUTION_VERSION,
    "xgb": XGB_CATEGORICAL_EXECUTION_VERSION,
    "light": LIGHTGBM_CATEGORICAL_EXECUTION_VERSION,
    "cat": CATBOOST_CATEGORICAL_EXECUTION_VERSION,
}
RAW_FRAME_MODELS = TABPFN_MODELS | {"tabfm", "icl", "kumo", "causilo", "limix2", "ctx"}
#: The GBDTs with few-shot hyperparameters chosen per task type and support size
#: on the validation tables (`tools/tune_gbdt_fewshot.py`), as `<model>-tuned`.
#: They read the same input as their untuned model; the chosen settings live in
#: GBDT_TUNED_PARAMS_FILE and their hash is part of the execution contract, so
#: a cell scored under other settings is never read as this one. A task type
#: with no tuned settings in the file is refused. From the file's `cv_from_k`
#: labeled rows on, the model chooses among the file's `portfolio` settings by
#: inner CV on its support rows (`tabgym/benchmark/gbdt_portfolio_cv.py`).
TUNED_SUFFIX = "-tuned"
GBDT_TUNED_PARAMS_FILE = Path(__file__).with_name("gbdt_fewshot_params.json")
TUNED_GBDT_MODELS = frozenset({"xgb-tuned", "light-tuned", "cat-tuned"})
#: RealMLP with few-shot settings, as `realmlp-tuned`. The same tool chooses its
#: settings on the same tables (`--models realmlp`), and the settings go into
#: their own file, so a new RealMLP tuning does not change the GBDT contracts.
#: From `cv_from_k` rows on, it chooses among its portfolio by inner CV, as the
#: tuned GBDTs do.
REALMLP_TUNED_PARAMS_FILE = Path(__file__).with_name("realmlp_fewshot_params.json")
TUNED_MLP_MODELS = frozenset({"realmlp-tuned"})
TUNED_MODELS = TUNED_GBDT_MODELS | TUNED_MLP_MODELS
#: The tuned GBDTs with the text features of TILE or CASE, as `<model>-tuned-tile`
#: and `<model>-tuned-case`: each maps to its tuned model. The `-tile` model reads
#: the `TILEFeatures` frame in place of its e5 input, as `causilo-tile` does. The
#: `-case` model reads its usual input plus the 32 PCA components of the CASE row
#: embeddings, as CASE is appended to the input of the model that it wraps. Both
#: read only the caches of the GPU stages, and keep the tuned settings of their
#: tuned model.
TEXT_INTERFACE_GBDTS = {f"{gbdt}-{kind}": gbdt for gbdt in sorted(TUNED_MODELS) for kind in ("tile", "case")}
TEXT_INTERFACE_MODELS.update({name: tuned.removesuffix(TUNED_SUFFIX) for name, tuned in TEXT_INTERFACE_GBDTS.items()})
#: TabPFN v3.5 with the text features of TILE or CASE, read as the GBDTs read them:
#: `-tile` takes the `TILEFeatures` frame in place of the e5 input, `-case` its usual
#: input plus the 32 CASE columns.
TEXT_INTERFACE_TABPFN = {f"tabpfnv3p5-{kind}": "tabpfnv3p5" for kind in ("tile", "case")}
TEXT_INTERFACE_MODELS.update(TEXT_INTERFACE_TABPFN)
#: TabICLv2, Kumo Tabular and LimiX-2 with the text features of TILE or CASE, read as
#: TabPFN v3.5 reads them.
TEXT_INTERFACE_TFMS = {f"{base}-{kind}": base for base in ("icl", "kumo", "limix2") for kind in ("tile", "case")}
TEXT_INTERFACE_MODELS.update(TEXT_INTERFACE_TFMS)
#: The models whose text-interface input wraps the input of another model.
WRAPPED_TEXT_INTERFACE_MODELS = frozenset({*TEXT_INTERFACE_GBDTS, *TEXT_INTERFACE_TABPFN, *TEXT_INTERFACE_TFMS})


def text_interface_kind(name: str) -> str | None:
    """`tile` or `case` for a model that reads a text-interface cache, else None."""

    if name not in TEXT_INTERFACE_MODELS:
        return None
    return "tile" if name.endswith("-tile") else "case"
#: The GBDTs tuned on each support set by TabSTAR's random search with 5-fold
#: inner cross-validation (`tabgym/benchmark/gbdt_inner_cv.py`), as
#: `<model>-opt`, after TabSTAR's `xgbopt`. They read the input of their
#: untuned model and do classification and regression.
OPT_SUFFIX = "-opt"
OPT_GBDT_MODELS = frozenset({"xgb-opt", "light-opt", "cat-opt"})
CATEGORICAL_MODELS = frozenset({"xgb", "light", "cat"})


def base_model_name(name: str) -> str:
    """The library a model name fits: `xgb-tuned` fits XGBoost."""

    if name in ROFE_MODELS:
        return ROFE_MODELS[name]
    if name in RAW_TEXT_MODELS:
        return RAW_TEXT_MODELS[name]
    if name in TEXT_INTERFACE_MODELS:
        return TEXT_INTERFACE_MODELS[name]
    if name in OPT_GBDT_MODELS:
        return name.removesuffix(OPT_SUFFIX)
    return name.removesuffix(TUNED_SUFFIX) if name in TUNED_MODELS else name


@functools.cache
def _tuned_params_table(model: str = "") -> dict:
    """The settings file of a tuned model: RealMLP has its own file, the GBDTs share one."""

    path = REALMLP_TUNED_PARAMS_FILE if model == "realmlp" else GBDT_TUNED_PARAMS_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def _tuned_settings(model: str, task_type: str) -> dict:
    """The tuned settings of one GBDT and task type, by support size ({} if none).

    The file holds `{task_type: {model: {k: settings}}}`; a file of the older
    layout `{model: {k: settings}}` holds classification only.
    """

    table = _tuned_params_table(model)
    if "classification" in table or "regression" in table:
        return table.get(task_type, {}).get(model, {})
    return table.get(model, {}) if task_type == "classification" else {}


def tuned_params(name: str, support_size: int, task_type: str = "classification") -> dict:
    """The tuned settings of `name` for a support of `support_size` rows.

    A support size above the largest tuned one takes the largest tuned one's
    settings.
    """

    by_size = _tuned_settings(base_model_name(name), task_type)
    if not by_size:
        raise ValueError(f"{name} has no tuned settings for {task_type}")
    sizes = sorted(int(size) for size in by_size)
    chosen = max([size for size in sizes if size <= support_size], default=sizes[0])
    return dict(by_size[str(chosen)])


def tuned_portfolio(name: str, support_size: int, task_type: str) -> list[dict]:
    """The settings among which `name` chooses by inner CV on a support of `support_size` rows.

    The file's `portfolio` holds, per task type, model and support size, the best
    few candidates on the validation tables, best first; `cv_from_k` is the
    smallest support size that chooses among them. Empty below it, or when the
    file has no portfolio: the model then fits its fixed setting.
    """

    table = _tuned_params_table(base_model_name(name))
    if support_size < int(table.get("cv_from_k") or 10**9):
        return []
    by_size = table.get("portfolio", {}).get(task_type, {}).get(base_model_name(name), {})
    sizes = sorted(int(size) for size in by_size)
    if not sizes:
        return []
    chosen = max([size for size in sizes if size <= support_size], default=sizes[0])
    return [dict(settings) for settings in by_size[str(chosen)]]


def tuned_execution_version(name: str) -> str:
    """The base contract plus a hash of the settings the tuned model uses."""

    import hashlib

    settings = {task: _tuned_settings(base_model_name(name), task) for task in ("classification", "regression")}
    if not settings["regression"]:
        settings = settings["classification"]  # the hash of a classification-only file stays as it was
    table = _tuned_params_table(base_model_name(name))
    if table.get("portfolio"):
        settings = {"fixed": settings, "cv_from_k": table.get("cv_from_k"),
                    "portfolio": {task: table["portfolio"].get(task, {}).get(base_model_name(name), {})
                                  for task in ("classification", "regression")}}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    return f"{EXECUTION_CONTRACTS[base_model_name(name)][1]}-fewshot-tuned-{digest}"
#: The execution-contract field each model records, and the value this build
#: writes. An artifact carrying another value came from different code, so it
#: cannot stand in for a rerun. The constant baselines (majority, median, mean) read
#: no features, record no execution version and need none.
EXECUTION_CONTRACTS: dict[str, tuple[str, str]] = {
    "tabpfnv2p5": ("tabpfn_execution_version", TABPFN_EXECUTION_VERSION),
    "tabpfnv3": ("tabpfnv3_execution_version", TABPFNV3_EXECUTION_VERSION),
    "tabpfnv3p5": ("tabpfnv35_execution_version", TABPFNV35_EXECUTION_VERSION),
    "tabpfnv3p5-rofe": ("tabpfnv35_rofe_execution_version", TABPFNV35_ROFE_EXECUTION_VERSION),
    "tabfm": ("tabfm_execution_version", TABFM_EXECUTION_VERSION),
    "icl": ("tabicl_execution_version", TABICL_EXECUTION_VERSION),
    "ctx": ("contexttab_execution_version", CONTEXTTAB_EXECUTION_VERSION),
    "kumo": ("kumo_execution_version", KUMO_EXECUTION_VERSION),
    "causilo": ("causilo_execution_version", CAUSILO_EXECUTION_VERSION),
    "causilo-rofe": ("causilo_rofe_execution_version", CAUSILO_ROFE_EXECUTION_VERSION),
    "limix2": ("limix2_execution_version", LIMIX2_EXECUTION_VERSION),
    "limix2-raw": ("limix2_raw_execution_version", LIMIX2_RAW_TEXT_EXECUTION_VERSION),
    "causilo-tile": ("causilo_tile_execution_version", CAUSILO_TILE_EXECUTION_VERSION),
    "causilo-case": ("causilo_case_execution_version", CAUSILO_CASE_EXECUTION_VERSION),
    "kumo-tlp": ("kumo_tlp_execution_version", KUMO_TLP_EXECUTION_VERSION),
    "xgb": ("xgb_execution_version", XGB_EXECUTION_VERSION),
    "light": ("lightgbm_execution_version", LIGHTGBM_EXECUTION_VERSION),
    "cat": ("catboost_execution_version", CATBOOST_EXECUTION_VERSION),
    "logreg": ("logreg_execution_version", LOGREG_EXECUTION_VERSION),
    "realmlp": ("realmlp_execution_version", REALMLP_EXECUTION_VERSION),
}
EXECUTION_CONTRACTS.update({
    name: (f"{base_model_name(name).replace('light', 'lightgbm').replace('cat', 'catboost')}"
           f"_tuned_execution_version", tuned_execution_version(name))
    for name in sorted(TUNED_MODELS)
})
ENCODED_EXECUTION_VERSIONS.update({name: EXECUTION_CONTRACTS[name][1] for name in TUNED_MODELS})
#: A tuned GBDT with TILE replaces its e5 text features with the TILE frame; with
#: CASE it keeps them and appends the CASE columns of the `causilo-case` cache.
TEXT_INTERFACE_GBDT_SUFFIXES = {"tile": "-tile-85f3c6b-llama3.1-8b-d04e592b-l14-te-drop-v1",
                                "case": "-case-f0bbd5a-bf2775b4-crossfit-pca32-v1"}
EXECUTION_CONTRACTS.update({
    name: (f"{EXECUTION_CONTRACTS[tuned][0].removesuffix('_execution_version')}_{text_interface_kind(name)}"
           "_execution_version",
           EXECUTION_CONTRACTS[tuned][1] + TEXT_INTERFACE_GBDT_SUFFIXES[text_interface_kind(name)])
    for name, tuned in sorted(TEXT_INTERFACE_GBDTS.items())
})
EXECUTION_CONTRACTS.update({
    name: (f"tabpfnv35_{text_interface_kind(name)}_execution_version",
           EXECUTION_CONTRACTS[base][1] + TEXT_INTERFACE_GBDT_SUFFIXES[text_interface_kind(name)])
    for name, base in sorted(TEXT_INTERFACE_TABPFN.items())
})
EXECUTION_CONTRACTS.update({
    name: (f"{EXECUTION_CONTRACTS[base][0].removesuffix('_execution_version')}_{text_interface_kind(name)}"
           "_execution_version",
           EXECUTION_CONTRACTS[base][1] + TEXT_INTERFACE_GBDT_SUFFIXES[text_interface_kind(name)])
    for name, base in sorted(TEXT_INTERFACE_TFMS.items())
})


def opt_execution_version(name: str) -> str:
    """The base contract plus the inner-CV search and its number of trials."""

    from tabgym.benchmark import gbdt_inner_cv

    return (f"{EXECUTION_CONTRACTS[base_model_name(name)][1]}-{gbdt_inner_cv.CONTRACT_VERSION}"
            f"-t{gbdt_inner_cv.TRIALS}")


EXECUTION_CONTRACTS.update({
    name: (f"{base_model_name(name).replace('light', 'lightgbm').replace('cat', 'catboost')}"
           f"_opt_execution_version", opt_execution_version(name))
    for name in sorted(OPT_GBDT_MODELS)
})
ENCODED_EXECUTION_VERSIONS.update({name: EXECUTION_CONTRACTS[name][1] for name in OPT_GBDT_MODELS})
#: Logistic regression has had only the one input.
ENCODED_EXECUTION_VERSIONS["logreg"] = LOGREG_EXECUTION_VERSION
ENCODED_EXECUTION_VERSIONS["realmlp"] = REALMLP_EXECUTION_VERSION
#: Causilo has had only the one input.
ENCODED_EXECUTION_VERSIONS["causilo"] = CAUSILO_EXECUTION_VERSION
#: RoFE has had only the one input.
ENCODED_EXECUTION_VERSIONS["tabpfnv3p5-rofe"] = TABPFNV35_ROFE_EXECUTION_VERSION
ENCODED_EXECUTION_VERSIONS["causilo-rofe"] = CAUSILO_ROFE_EXECUTION_VERSION
#: LimiX-2 has had only the one input of each model.
ENCODED_EXECUTION_VERSIONS["limix2"] = LIMIX2_EXECUTION_VERSION
ENCODED_EXECUTION_VERSIONS["limix2-raw"] = LIMIX2_RAW_TEXT_EXECUTION_VERSION
#: The text-suite contracts. `use_image_contract` rewrites EXECUTION_CONTRACTS
#: for a corpus with image columns; this copy keeps the originals.
BASE_EXECUTION_CONTRACTS: dict[str, tuple[str, str]] = dict(EXECUTION_CONTRACTS)
#: The error that the regression rows of a TabICL cell carried before
#: TabICLRegressor. The loaders read such a cell as classification only.
TABICL_REGRESSION_NA_MESSAGE = (
    "TabICL regression is not applicable (classification-only)"
)
MAJORITY_REGRESSION_NA_MESSAGE = (
    "Majority vote regression is not applicable (classification-only)"
)
MEDIAN_CLASSIFICATION_NA_MESSAGE = (
    "Support-median classification is not applicable (regression-only)"
)
MEAN_CLASSIFICATION_NA_MESSAGE = (
    "Support-mean classification is not applicable (regression-only)"
)
LOGREG_REGRESSION_NA_MESSAGE = (
    "Logistic regression is not applicable to regression (classification-only)"
)
#: The constant baselines: the support majority for classification and the
#: support median and support mean for regression. None reads the features, so
#: they anchor the floor of a rating pool the way an intercept-only model does.
CONSTANT_MODELS = frozenset({"majority", "median", "mean"})


KUMO_TLP_REGRESSION_NA_MESSAGE = "kumo-tlp does classification only"


def ensure_model_supports_task(model_name: str, task_type: str) -> None:
    """Reject unsupported model/task pairs before any fallback can score them."""

    if (model_name in TUNED_MODELS or model_name in TEXT_INTERFACE_GBDTS) and not _tuned_settings(
            base_model_name(model_name), task_type):
        raise ValueError(f"{model_name} has no tuned settings for {task_type}")
    if model_name == "majority" and task_type == "regression":
        raise ValueError(MAJORITY_REGRESSION_NA_MESSAGE)
    if model_name == "median" and task_type == "classification":
        raise ValueError(MEDIAN_CLASSIFICATION_NA_MESSAGE)
    if model_name == "mean" and task_type == "classification":
        raise ValueError(MEAN_CLASSIFICATION_NA_MESSAGE)
    if model_name == "logreg" and task_type == "regression":
        raise ValueError(LOGREG_REGRESSION_NA_MESSAGE)
    if model_name == "kumo-tlp" and task_type == "regression":
        raise ValueError(KUMO_TLP_REGRESSION_NA_MESSAGE)


def support_median(targets) -> float:
    """The regression constant baseline: the median of the support targets."""

    import pandas as pd

    values = pd.Series(targets).astype(float)
    if values.empty or not values.notna().any():
        raise ValueError("support median needs at least one finite target")
    return float(values.median())


def support_mean(targets) -> float:
    """The regression constant baseline: the mean of the support targets."""

    import pandas as pd

    values = pd.Series(targets).astype(float)
    if values.empty or not values.notna().any():
        raise ValueError("support mean needs at least one finite target")
    return float(values.mean())


def majority_vote(labels, class_choices) -> tuple[str, dict[str, float]]:
    """Return the support majority and empirical support-label probabilities.

    Lexicographic tie-breaking makes the hard prediction reproducible.  The
    empirical frequencies, rather than a one-hot hard vote, retain the amount
    of support evidence and permit proper ROC-AUC and log-loss evaluation.
    """

    import pandas as pd

    observed = [str(label) for label in labels if not pd.isna(label)]
    if not observed:
        raise ValueError("support set has no observed labels")
    counts = Counter(observed)
    largest = max(counts.values())
    predicted = min(label for label, count in counts.items() if count == largest)
    denominator = float(sum(counts.values()))
    probabilities = {
        str(label): counts.get(str(label), 0) / denominator
        for label in class_choices
    }
    return predicted, probabilities


#: The packages each baseline imports to fit. A model in
#: ``TEXT_EMBEDDED_MODELS`` also needs the e5 text embedder.
MODEL_PACKAGES = {
    "xgb": ("xgboost",), "light": ("lightgbm",), "cat": ("catboost",),
    "tabpfnv2p5": ("tabpfn",), "tabpfnv3": ("tabpfn",), "tabpfnv3p5": ("tabpfn",),
    "tabfm": ("tabfm", "torch"), "ctx": ("sap_rpt_oss",), "icl": ("tabicl",), "kumo": ("sdm", "torch"),
    "causilo": ("causilo", "torch"),
    "limix2": ("ldm_limix", "torch"),
    "kumo-tlp": ("sdm.models.kumo.tlp", "torch", "transformers"),
    "majority": (),
    "median": (), "mean": (), "logreg": ("sklearn",),
    "realmlp": ("pytabkit", "torch"),
}
TEXT_EMBEDDER_PACKAGES = ("sentence_transformers", "transformers")


def required_packages(model: str) -> tuple[str, ...]:
    """The packages that `model` imports when it scores an episode."""

    name = base_model_name(model)
    packages = MODEL_PACKAGES[name]
    if name in TEXT_EMBEDDED_MODELS and text_interface_kind(model) != "tile" and model not in RAW_TEXT_MODELS:
        packages = (*packages, *TEXT_EMBEDDER_PACKAGES)
    if text_interface_kind(model) == "tile":
        packages = (*packages, "tile", "skrub")
    if model == "causilo-case":
        packages = ("causilo", "torch", "multabench")
    return tuple(dict.fromkeys(packages))


def missing_packages(model: str) -> list[str]:
    """The required packages of `model` that this environment cannot import."""

    import importlib

    missing = []
    for package in required_packages(model):
        try:
            importlib.import_module(package)
        except ImportError as error:
            missing.append(f"{package} ({type(error).__name__}: {error})")
    return missing


#: Error prefixes of a missing package. Such an error is a fault of the
#: environment, not a refusal of the model, so it never enters a final file.
IMPORT_FAILURE_PREFIXES = ("ModuleNotFoundError:", "ImportError:")


def is_import_failure(row: dict) -> bool:
    """True if the row records an import failure as its error."""

    return str(row.get("error", "")).startswith(IMPORT_FAILURE_PREFIXES)


def load_partial_rows(path: Path, episodes, model_name: str,
                      preprocessing: str = PREPROCESSING_VERSION) -> list[dict]:
    """Load a valid completed prefix, rejecting stale or reordered work."""

    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid partial baseline row {line_number}: {error}"
                ) from error
            if line_number > len(episodes):
                raise ValueError("partial baseline has more rows than the frozen corpus")
            expected = episodes[line_number - 1]
            if row.get("episode_id") != expected.episode_id:
                raise ValueError("partial baseline is not a prefix of the frozen corpus")
            if row.get("model") != model_name:
                raise ValueError("partial baseline belongs to another model")
            if row.get("preprocessing_version") != preprocessing:
                raise ValueError("partial baseline uses another preprocessing contract")
            contract = EXECUTION_CONTRACTS.get(model_name)
            if contract is not None and row.get(contract[0]) != contract[1]:
                raise ValueError(
                    f"partial {model_name} baseline uses another execution contract"
                )
            rows.append(row)
    return rows


def completed_output_reason(
    path: Path, *, model: str, episodes, split_manifest_id: str,
    preprocessing: str = PREPROCESSING_VERSION,
) -> str | None:
    """What the artifact at `path` already holds for this run, or None to score it.

    The checkpoint is removed once the final artifact is written, so a model that
    finished is indistinguishable from one that never started: a requeued Slurm
    job restarts its whole chain and rescores work that is already on disk. This
    reads the artifact instead and reports what it covers.

    An artifact answers this run only when the model, the split manifest, the
    preprocessing contract, the model's execution contract and the episode
    corpus all agree. The corpus is compared by count and by the first and last
    episode id, which are seeded from the table and support size, so two corpora
    of equal length stay distinct. The episode directory is not compared: the
    same corpus lives under a different root on each host, and the ids pin it.
    """

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if payload is None:
        # box-a may hold the finished file that evict-committed removed here.
        header = finished_header(path)
        payload = stub_payload(header) if header else None
    return completed_payload_reason(payload, model=model, episodes=episodes,
                                    split_manifest_id=split_manifest_id, preprocessing=preprocessing)


def completed_payload_reason(
    payload, *, model: str, episodes, split_manifest_id: str, preprocessing: str,
) -> str | None:
    if not isinstance(payload, dict) or payload.get("format_version") != "episode-baselines-v1":
        return None
    if payload.get("model") != model:
        return None
    if payload.get("split_manifest_id") != split_manifest_id:
        return None
    if payload.get("preprocessing_version") != preprocessing:
        return None
    contract = EXECUTION_CONTRACTS.get(model)
    if contract is not None and payload.get(contract[0]) != contract[1]:
        return None
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != len(episodes):
        return None
    if payload.get("episode_count") != len(episodes):
        return None
    for index in {0, len(episodes) - 1} if episodes else set():
        if predictions[index].get("episode_id") != episodes[index].episode_id:
            return None
    succeeded = payload.get("succeeded", len(predictions))
    return (
        f"{model} scored on {len(predictions)} episodes "
        f"({succeeded} ok) over {payload.get('tables_scored')} tables"
    )


def import_failure_refusal(rows: list[dict]) -> str | None:
    """Why the final file must not be written, or None if it can be written.

    A row that failed on a missing package says nothing about the model. The
    caller keeps the checkpoint and writes no final file, so a run in a good
    environment scores those rows again.
    """

    failed = [row for row in rows if is_import_failure(row)]
    if not failed:
        return None
    return (f"REFUSED: {len(failed)}/{len(rows)} episodes failed on an import "
            f"({failed[0]['error']}). Fix the environment and run the cell again; "
            "the checkpoint is kept and no final file is written.")


def load_or_quarantine_partial(path: Path, episodes, model_name: str,
                               preprocessing: str = PREPROCESSING_VERSION) -> list[dict]:
    """Resume a valid prefix or preserve a stale prefix before starting anew."""

    try:
        rows = load_partial_rows(path, episodes, model_name, preprocessing)
    except ValueError as error:
        stale = path.with_name(f"{path.name}.stale-{time.time_ns()}")
        path.replace(stale)
        print(f"quarantined stale checkpoint {path} -> {stale}: {error}", flush=True)
        return []
    failed = next((index for index, row in enumerate(rows) if is_import_failure(row)), None)
    if failed is None:
        return rows
    # A row that failed on a missing package is scored again. The checkpoint
    # keeps the prefix before the first such row; the old file is kept aside.
    stale = path.with_name(f"{path.name}.stale-{time.time_ns()}")
    path.replace(stale)
    kept = rows[:failed]
    with path.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"checkpoint {path}: row {failed + 1} failed on an import; resuming after "
          f"{len(kept)} rows (old checkpoint -> {stale})", flush=True)
    return kept


def load_realized_support(rendered_dir) -> tuple[dict[str, int], str | None]:
    """Episode id -> support rows the rendered prompt kept, and the corpus id.

    The renderer keeps a prefix of the episode's support list, so the count
    alone names the rows: ``support_row_ids[:count]``.
    """

    rendered_dir = Path(rendered_dir)
    counts: dict[str, int] = {}
    for path in list_shards(rendered_dir):
        with open_shard_text(path) as handle:
            for line in handle:
                record = json.loads(line)
                source = record["source_episode"]
                episode_id = source["episode_id"] if isinstance(source, dict) else source
                counts[episode_id] = int(record["realized_support_count"])
    if not counts:
        raise ValueError(f"no rendered records under {rendered_dir}")
    # A label-corrected render (tabgym.data.label_corrections) renamed the
    # episodes of a corrected table, while the source corpus keeps their old
    # ids. Its audit file maps old id to new id; the old id gets the same count,
    # so a source episode of that table finds its rendered record.
    from tabgym.data.label_corrections import corrected_render_dir

    audit = corrected_render_dir(rendered_dir) / "label-correction.json"
    if audit.exists():
        for old_id, new_id in json.loads(audit.read_text(encoding="utf-8"))["episode_id_map"].items():
            if new_id in counts and old_id not in counts:
                counts[old_id] = counts[new_id]
    manifest = rendered_dir / "manifest.json"
    manifest_id = (
        json.loads(manifest.read_text(encoding="utf-8")).get("manifest_id")
        if manifest.exists() else None
    )
    return counts, manifest_id


def reusable_full_support_rows(path, *, model: str, episodes, realized: dict[str, int],
                               split_manifest_id: str) -> dict[str, dict]:
    """Full-support predictions that a realized-support run can take over unchanged.

    An episode whose prompt kept every support row gives the baseline the same
    fit input under both contracts, so the full-support prediction is the
    realized-support one. Only rows from an artifact on the same model, split
    manifest, plain preprocessing contract and execution contract qualify, and
    only error-free rows of untruncated episodes are taken.
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("model") != model:
        raise ValueError(f"{path} holds {payload.get('model')}, not {model}")
    if payload.get("split_manifest_id") != split_manifest_id:
        raise ValueError(f"{path} was scored on another split manifest")
    if payload.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError(f"{path} is not a plain full-support artifact")
    contract = EXECUTION_CONTRACTS.get(model)
    if contract is not None and payload.get(contract[0]) != contract[1]:
        raise ValueError(f"{path} was scored under another {contract[0]}")
    full = {episode.episode_id: len(episode.support_row_ids) for episode in episodes}
    reusable = {}
    for row in payload.get("predictions", ()):
        episode_id = row.get("episode_id")
        if "error" in row or episode_id not in full:
            continue
        if row.get("support_size") != full[episode_id] or realized.get(episode_id) != full[episode_id]:
            continue
        reusable[episode_id] = row
    return reusable


def constant_support_value(values):
    """The sole observed support target, or None when a model fit is needed."""

    observed = values.dropna()
    return observed.iloc[0] if len(observed) and observed.nunique() == 1 else None


def pin_tabpfn_weights_in_memory(model, task_type: str) -> None:
    """Replace disk-backed model paths with the exact already-loaded weights.

    TabPFN's normal ``fit`` calls its model loader every time. BeyondArena has a
    distinct support set for every query, so that turns 35,610 small inferences
    into 35,610 weight loads. ModelSpecs is TabPFN's supported route for passing
    preloaded immutable weights back into the next fit; preprocessing, ensemble
    construction, random seed, and prediction still run independently per episode.
    """

    from tabpfn.base import ClassifierModelSpecs, RegressorModelSpecs

    if task_type == "regression":
        specs = [
            RegressorModelSpecs(
                loaded, architecture, model.inference_config_,
                model.znorm_space_bardist_,
            )
            for loaded, architecture in zip(model.models_, model.configs_, strict=True)
        ]
    else:
        specs = [
            ClassifierModelSpecs(loaded, architecture, model.inference_config_)
            for loaded, architecture in zip(model.models_, model.configs_, strict=True)
        ]
    model.model_path = specs[0] if len(specs) == 1 else specs


def pin_tabicl_weights_in_memory(model) -> None:
    """Keep TabICL's loaded immutable checkpoint across independent fits."""

    # TabICL.fit rebuilds all episode-specific state after _load_model(). The
    # private load method does only checkpoint IO/model construction, so replacing
    # it after the first successful fit avoids repeated disk loads without carrying
    # labels, transforms, caches, or ensemble state from one episode to another.
    model._load_model = lambda: None
    model._tabgym_weights_pinned = True


def build_model(name: str, seed: int, task_type: str, overrides: dict | None = None):
    """Instantiate a baseline configured for few-shot support sets.

    Library defaults assume thousands of training rows and silently refuse to
    split on a handful. LightGBM's min_child_samples=20 means a 32-row support
    set produces no split at all, so the model returns the majority class at
    every shot count; measured on TabArena, all 23 classification tables gave a
    single constant prediction at K=16, and XGBoost did the same at K=4.
    Reporting that would describe the defaults, not the methods, so leaf-size and
    split constraints are relaxed to the point where a K-row support set can
    actually be fitted.
    """

    regression = task_type == "regression"
    overrides = dict(overrides or {})
    if name == "xgb":
        from xgboost import XGBClassifier, XGBRegressor

        cls = XGBRegressor if regression else XGBClassifier
        return cls(**{
            "random_state": seed, "n_jobs": 4, "verbosity": 0,
            "n_estimators": 100, "max_depth": 3, "learning_rate": 0.3,
            "min_child_weight": 0,       # allow leaves backed by one row
            "reg_lambda": 1.0,
            "enable_categorical": True,  # pandas `category` columns split natively
            **overrides,
        })
    if name == "light":
        from lightgbm import LGBMClassifier, LGBMRegressor

        cls = LGBMRegressor if regression else LGBMClassifier
        return cls(**{
            "random_state": seed, "n_jobs": 4, "verbose": -1,
            "n_estimators": 100, "num_leaves": 4, "learning_rate": 0.3,
            "min_child_samples": 1,      # default 20 blocks every split here
            "min_split_gain": 0.0, "min_data_in_bin": 1, "subsample": 1.0,
            "colsample_bytree": 1.0,
            **overrides,
        })
    if name == "cat":
        from catboost import CatBoostClassifier, CatBoostRegressor

        cls = CatBoostRegressor if regression else CatBoostClassifier
        # CATBOOST_THREADS caps CatBoost's thread pool, which is otherwise the
        # whole node's: sharded cells run several processes in one allocation.
        # The fit is the same at any thread count.
        threads = os.environ.get("CATBOOST_THREADS")
        return cls(**{
            "random_seed": seed, "verbose": 0, "allow_writing_files": False,
            "iterations": 100, "depth": 3, "learning_rate": 0.3,
            "min_data_in_leaf": 1, **({"thread_count": int(threads)} if threads else {}),
            **overrides,
        })
    if name == "tabpfnv2p5":
        from tabpfn.constants import ModelVersion

        if regression:
            from tabpfn import TabPFNRegressor

            return TabPFNRegressor.create_default_for_version(
                ModelVersion.V2_5, random_state=seed, inference_config=dict(TABPFN_INFERENCE_CONFIG),
            )
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2_5, random_state=seed, inference_config=dict(TABPFN_INFERENCE_CONFIG),
        )
    if name in {"tabpfnv3", "tabpfnv3p5"}:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion

        cls = TabPFNRegressor if regression else TabPFNClassifier
        version = ModelVersion.V3 if name == "tabpfnv3" else ModelVersion.V3_5
        return cls.create_default_for_version(
            version, random_state=seed, inference_config=dict(TABPFN_INFERENCE_CONFIG),
        )
    if name == "tabfm":
        return build_tabfm_model(seed, task_type)
    if name == "ctx":
        return build_contexttab_model(seed, task_type)
    if name == "logreg":
        if regression:
            raise ValueError(LOGREG_REGRESSION_NA_MESSAGE)
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    if name == "realmlp":
        return RealMLPEstimator(seed, task_type, overrides)
    if name == "icl":
        if regression:
            from tabicl import TabICLRegressor

            return TabICLRegressor(random_state=seed, checkpoint_version=TABICL_REGRESSOR_CHECKPOINT)
        from tabicl import TabICLClassifier

        return TabICLClassifier(random_state=seed)
    if name == "kumo":
        return KumoTabularEstimator(seed, task_type)
    if name == "causilo":
        return build_causilo_model(seed, task_type)
    if name == "limix2":
        return LimiX2Estimator(task_type)
    raise ValueError(f"unknown baseline: {name}")


def build_causilo_model(seed: int, task_type: str):
    """Causilo 1.5 in its default mode on the device of this process.

    The estimator keeps its loaded weights between fits, so one instance per
    task type serves every episode; `random_state` seeds each fit.
    """

    import causilo
    import torch
    from causilo import CausiloClassifier, CausiloRegressor

    if causilo.__version__ != CAUSILO_PACKAGE_VERSION:
        raise RuntimeError(f"causilo {causilo.__version__} is installed; the contract needs {CAUSILO_PACKAGE_VERSION}")
    # A hidden GPU (CUDA_VISIBLE_DEVICES=-1) leaves the CPU, as for Kumo.
    device = "cuda" if torch.cuda.device_count() > 0 else "cpu"
    cls = CausiloRegressor if task_type == "regression" else CausiloClassifier
    return cls(random_state=int(seed), device=device, model_version="1.5")


class LimiX2Estimator:
    """LimiX-2 behind the fit, predict and predict_proba interface.

    The constructor loads the weights of one task type, so one instance per
    task type stays in memory across episodes. LimiX has no fit step: `fit`
    keeps the support rows, and one call of the predictor reads the support
    rows and the query rows. For classification `classes_` holds the integer
    codes that `fit` got, in the order of the probability columns; for
    regression `predict` gives the prediction on the scale of the targets.
    """

    def __init__(self, task_type: str):
        import os

        import ldm_limix
        import torch
        from huggingface_hub import hf_hub_download

        self.task_type = task_type
        self.random_state = 0
        # A hidden GPU (CUDA_VISIBLE_DEVICES empty) leaves is_available() true
        # and the first CUDA call failing, so count the devices instead.
        device = torch.device("cuda" if torch.cuda.device_count() > 0 else "cpu")
        weights = hf_hub_download(repo_id=LIMIX2_WEIGHTS_REPO, filename=LIMIX2_WEIGHTS_FILE,
                                  revision=LIMIX2_WEIGHTS_REVISION)
        config = os.path.join(os.path.dirname(ldm_limix.__file__), "config", LIMIX2_CONFIGS[task_type])
        self.model = ldm_limix.LimiXPredictor(device, weights, config, seed=0)
        self.classes_ = None
        self._support = self._last_query = self._last_output = None

    def fit(self, x_support, y_support):
        import numpy as np
        import pandas as pd

        target = pd.Series(y_support)
        if self.task_type == "regression":
            y = target.astype(float).to_numpy()
        else:
            y = target.astype(int).to_numpy()
            self.classes_ = sorted(int(code) for code in np.unique(y))
        self._support = (x_support, y)
        self._last_query = self._last_output = None
        return self

    def _output(self, x_query):
        import numpy as np

        if self._last_query is not x_query:
            x_support, y = self._support
            task = "Regression" if self.task_type == "regression" else "Classification"
            output = self.model.predict(x_support, y, x_query, task_type=task)
            output = output.detach().float().cpu().numpy() if hasattr(output, "detach") else np.asarray(output, float)
            if self.task_type != "regression" and output.shape[1] != len(self.classes_):
                raise ValueError(f"LimiX gave {output.shape[1]} class columns for {len(self.classes_)} classes")
            self._last_query, self._last_output = x_query, output
        return self._last_output

    def predict_proba(self, x_query):
        output = self._output(x_query)
        return output / output.sum(axis=1, keepdims=True)

    def predict(self, x_query):
        output = self._output(x_query)
        if self.task_type == "regression":
            return output.reshape(-1)
        return [self.classes_[int(column)] for column in output.argmax(axis=1)]


class KumoTabularEstimator:
    """Kumo Tabular behind the fit, predict and predict_proba interface.

    The constructor loads the weights of one task type, so one instance per
    task type stays in memory across episodes. `random_state` seeds the
    estimator ensemble of each fit. `fit` infers the semantic type of each
    column from the support frame and applies the same types to the query
    frame. For classification `classes_` holds the integer codes that `fit`
    got, in the order of the probability columns; for regression `predict`
    gives the median of the 999 predicted quantiles.
    """

    def __init__(self, seed: int, task_type: str):
        import torch
        from sdm.models import KumoTabular

        self.task_type = task_type
        self.random_state = seed
        # A hidden GPU (CUDA_VISIBLE_DEVICES empty) leaves is_available() true
        # and the first CUDA call failing, so count the devices instead.
        self.device = torch.device("cuda" if torch.cuda.device_count() > 0 else "cpu")
        self.model = KumoTabular(task=task_type, size=KUMO_SIZE, device=self.device)
        self.classes_ = None
        self._stypes = None
        self._last_query = None
        self._last_output = None

    def _tensor(self, frame):
        import sdm

        if self._stypes is None:
            # Text detection is off, so every string column is a category; the
            # frame holds no date or text column.
            self._stypes = sdm.infer_stypes(frame, text="off", unsupported="error")
        return sdm.TableTensor.from_pandas(frame, self._stypes, device=self.device)

    def fit(self, x_support, y_support):
        import pandas as pd
        import sdm
        import torch

        self._stypes = None
        self._last_query = self._last_output = None
        x = self._tensor(x_support)
        if self.task_type == "regression":
            target = pd.DataFrame({"target": pd.Series(y_support).astype(float).to_numpy()})
            y = sdm.TableTensor.from_pandas(target, {"target": "numerical"}, device=self.device)
        else:
            codes = pd.Series(y_support).astype(int).to_numpy()
            target = pd.DataFrame({"target": [str(code) for code in codes]})
            y = sdm.TableTensor.from_pandas(target, {"target": "categorical"}, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(int(self.random_state))
        # One forward pass for all estimators: the same output as one pass per
        # estimator (the package default) in 60% of the time.
        self.model.fit(x, y, num_estimators=KUMO_NUM_ESTIMATORS,
                       estimator_batch_size=KUMO_NUM_ESTIMATORS, generator=generator)
        if self.task_type != "regression":
            self.classes_ = None
        return self

    def _output(self, x_query):
        import sdm

        if self._last_query is not x_query:
            output = self.model.predict(self._tensor(x_query))
            self._last_output = output.numerical.detach().float().cpu().numpy()
            if self.task_type != "regression":
                self.classes_ = [int(name) for name in output.columns[sdm.Stype.numerical]]
            self._last_query = x_query
        return self._last_output

    def predict_proba(self, x_query):
        if self.task_type == "regression":
            raise ValueError("predict_proba is for classification")
        return self._output(x_query)

    def predict(self, x_query):
        import numpy as np

        output = self._output(x_query)
        if self.task_type == "regression":
            # q001..q999: q500 is the median.
            return output[:, 499]
        return np.asarray(self.classes_)[output.argmax(axis=1)]


class RealMLPEstimator:
    """pytabkit's RealMLP-TD, set up as the MulTaBench paper runs it.

    The validation metric depends on the number of classes, which only `fit`
    knows, so `fit` builds the pytabkit model. REALMLP_THREADS sets the torch
    thread count (default 2) and REALMLP_DEVICE the device (default cpu): one
    fit on a few-shot support takes about one second on two CPU threads.
    `overrides` (the settings of `realmlp-tuned`) replace these settings and the
    pytabkit defaults.
    """

    def __init__(self, seed: int, task_type: str, overrides: dict | None = None):
        self.random_state = seed
        self.task_type = task_type
        self.overrides = dict(overrides or {})
        self.model = None
        self.classes_ = None

    def fit(self, x_support, y_support):
        import numpy as np
        from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor

        common = {"device": os.environ.get("REALMLP_DEVICE", "cpu"), "random_state": int(self.random_state),
                  "n_threads": int(os.environ.get("REALMLP_THREADS", "2")), "verbosity": 0}
        if self.task_type == "regression":
            self.model = RealMLP_TD_Regressor(**{**common, **self.overrides})
            self.model.fit(x_support, np.asarray(y_support, dtype=float))
            return self
        labels = np.asarray(y_support)
        metric = "cross_entropy" if len(np.unique(labels)) <= 2 else "1-auc_ovr"
        self.model = RealMLP_TD_Classifier(**{**common, "use_ls": False, "val_metric_name": metric,
                                              **self.overrides})
        self.model.fit(x_support, labels)
        self.classes_ = list(self.model.classes_)
        return self

    def predict_proba(self, x_query):
        return self.model.predict_proba(x_query)

    def predict(self, x_query):
        return self.model.predict(x_query)


def build_contexttab_model(seed: int, task_type: str):
    """ConTextTab (sap-rpt-1-oss) on a few-shot support set.

    The constructor downloads and loads the checkpoint, so an instance is built
    once per task type and reused; `acquire_model` re-seeds it per episode. A
    support set is far smaller than `max_context_size`, so the library sets
    `bagging_config` to 1 on every fit here and the 8-bag default never applies.
    """

    import os

    import numpy as np
    from sap_rpt_oss import SAP_RPT_OSS_Classifier, SAP_RPT_OSS_Regressor

    from tabgym.core.constants import HF_TOKEN

    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN

    class OneRowRegressor(SAP_RPT_OSS_Regressor):
        """The regressor with its one-row prediction fixed.

        sap-rpt-oss 1.0.1 collects each test chunk's `_predict` output and
        concatenates them, but a chunk of one row comes back as a NumPy scalar,
        which `np.concatenate` refuses. Every episode here has exactly one query
        row, so the upstream `predict` raises on all of them. Promoting each
        chunk to at least one dimension leaves the predicted values untouched.
        """

        def predict(self, X):
            import pandas as pd

            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X, columns=self.X_.columns)
            chunks = [
                np.atleast_1d(self._predict(X.iloc[start:start + self.test_chunk_size]))
                for start in range(0, len(X), self.test_chunk_size)
            ]
            return np.concatenate(chunks)

    cls = OneRowRegressor if task_type == "regression" else SAP_RPT_OSS_Classifier
    model = cls(max_context_size=8192, bagging=8)
    model.seed = seed
    if task_type == "regression":
        # sap-rpt-oss runs the model in float16 on a GPU below compute capability 8
        # and in bfloat16 above it, and it computes `logit * std + mean` in that
        # dtype. In float16 a target above 65504 (a salary) becomes inf. The
        # logits go to float32 before the rescale; the model output is the same.
        rescale = model.model.extract_prediction_regression

        def extract_prediction_regression(logits, *args, **kwargs):
            return rescale(logits.float(), *args, **kwargs)

        model.model.extract_prediction_regression = extract_prediction_regression
    return model


def load_tabfm_weights(task_type: str):
    """Load one pinned PyTorch TabFM checkpoint for a process and task type."""

    import torch
    from tabfm import tabfm_v1_0_0_pytorch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tabfm_v1_0_0_pytorch.load(model_type=task_type, device=device)


def relax_tabfm_category_threshold() -> None:
    """Make TabFM's feature encoder keep every observed category level.

    `TabFMClassifier.fit` builds its `TransformToNumerical` with the library
    default threshold and exposes no parameter for it, so the class the module
    resolves at fit time is replaced by a subclass whose default is
    `TABFM_MIN_CAT_FREQUENCY`. Idempotent; process-wide, which is what a
    dedicated scoring process wants.
    """

    from tabfm.src import classifier_and_regressor as module

    base = module.TransformToNumerical
    if getattr(base, "_tabgym_few_shot", False):
        return

    class FewShotTransformToNumerical(base):
        _tabgym_few_shot = True

        def __init__(self, *args, min_cat_frequency: int = TABFM_MIN_CAT_FREQUENCY, **kwargs):
            super().__init__(*args, min_cat_frequency=min_cat_frequency, **kwargs)

    module.TransformToNumerical = FewShotTransformToNumerical


#: A string whose exponent has this many digits or more can crash pandas' C
#: float parser (pandas 2.3: `pd.to_numeric(["9e0489621039826745"])` segfaults,
#: `"9e04896210"` raises), and hex identifiers such as MD5 hashes take that form.
_LONG_EXPONENT_DIGITS = 4


def guard_pandas_to_numeric() -> None:
    """Route long-exponent strings in `pandas.to_numeric` around the C parser.

    `is_text_column` and TabFM's column-type detection call `pd.to_numeric` on
    raw string columns; a hash-like identifier column then kills the process.
    Such a string is parsed by Python's `float` instead: a value `float`
    rejects is an unparseable string (raised, or NaN under `errors="coerce"`),
    as pandas treats one, and every other input goes to pandas unchanged.
    """

    import re

    import numpy as np
    import pandas as pd

    if getattr(pd.to_numeric, "_tabgym_guarded", False):
        return
    original = pd.to_numeric
    risky = re.compile(rf"[eE][+-]?\d{{{_LONG_EXPONENT_DIGITS},}}")

    def to_numeric(arg, *args, **kwargs):
        if isinstance(arg, pd.Series) and (pd.api.types.is_object_dtype(arg.dtype)
                                           or pd.api.types.is_string_dtype(arg.dtype)):
            values = arg.astype(object)
            flagged = [i for i, v in enumerate(values) if isinstance(v, str) and risky.search(v)]
            if flagged:
                values = values.copy()
                for position in flagged:
                    text = values.iloc[position]
                    try:
                        values.iloc[position] = float(text)
                    except ValueError:
                        if kwargs.get("errors", "raise") == "raise":
                            raise ValueError(
                                f'Unable to parse string "{text}" at position {position}') from None
                        values.iloc[position] = np.nan
                arg = values
        return original(arg, *args, **kwargs)

    to_numeric._tabgym_guarded = True
    pd.to_numeric = to_numeric


def build_tabfm_model(seed: int, task_type: str, *, weights=None):
    """Wrap immutable TabFM weights in fresh episode-specific sklearn state."""

    from tabfm import TabFMClassifier, TabFMRegressor

    relax_tabfm_category_threshold()
    guard_pandas_to_numeric()

    regression = task_type == "regression"
    if weights is None:
        weights = load_tabfm_weights(task_type)
    cls = TabFMRegressor if regression else TabFMClassifier
    return cls(model=weights, random_state=seed)


def acquire_model(name: str, episode, cache: dict[str, object]):
    """A model for this episode, seeded with the episode seed.

    TabPFN, Kumo Tabular, TabICL and ConTextTab are built once per task type and
    re-seeded, so their weights stay in memory across episodes. The other
    models are built again for each episode.
    """

    task_type = episode.task_type.value
    if name == "kumo-tlp":
        model = cache.get(name)
        if model is None:
            from tabgym.benchmark.kumo_tlp import KumoLabsTLPEstimator

            model = cache[name] = KumoLabsTLPEstimator(episode.episode_seed)
        model.random_state = episode.episode_seed
        return model
    if name == "causilo-case":
        key = f"upstream-causilo15:{task_type}"
        if key not in cache:
            from tabgym.benchmark.upstream_causilo import UpstreamCausilo15

            cache[key] = UpstreamCausilo15(task_type)
        return cache[key]
    name = ROFE_MODELS.get(name, name)
    name = RAW_TEXT_MODELS.get(name, name)
    name = TEXT_INTERFACE_GBDTS.get(name, name)
    name = TEXT_INTERFACE_MODELS.get(name, name)
    if name == "tabfm":
        # fit() stores episode-specific encoders and support rows on the sklearn
        # wrapper. Reuse only the immutable neural weights between episodes.
        key = f"tabfm-weights:{task_type}"
        weights = cache.get(key)
        if weights is None:
            weights = load_tabfm_weights(task_type)
            cache[key] = weights
        return build_tabfm_model(episode.episode_seed, task_type, weights=weights)
    if name in TUNED_MODELS:
        portfolio = tuned_portfolio(name, len(episode.support_row_ids), task_type)
        if portfolio:
            from tabgym.benchmark.gbdt_portfolio_cv import PortfolioCVGBDT

            return PortfolioCVGBDT(base_model_name(name), episode.episode_seed, task_type, portfolio)
        return build_model(base_model_name(name), episode.episode_seed, task_type,
                           overrides=tuned_params(name, len(episode.support_row_ids), task_type))
    if name in OPT_GBDT_MODELS:
        from tabgym.benchmark.gbdt_inner_cv import InnerCVTunedGBDT

        return InnerCVTunedGBDT(base_model_name(name), episode.episode_seed, task_type)
    if name not in ("tabpfnv2p5", "tabpfnv3", "tabpfnv3p5", "icl", "ctx", "kumo", "causilo", "limix2"):
        return build_model(name, episode.episode_seed, task_type)
    key = f"{name}:{task_type}"
    model = cache.get(key)
    if model is None:
        model = build_model(name, episode.episode_seed, task_type)
        cache[key] = model
    elif name == "ctx":
        # ConTextTab has no random_state; its own seed field drives sampling.
        model.seed = episode.episode_seed
    else:
        model.random_state = episode.episode_seed
    return model


def fit_and_pin_weights(name: str, model, x_support, y_support, task_type: str) -> None:
    """Fit on the support set; after the first fit keep loaded weights in memory."""

    if base_model_name(name) == "cat":
        model.fit(x_support, y_support, cat_features=catboost_cat_features(x_support))
    else:
        model.fit(x_support, y_support)
    if base_model_name(name) in TABPFN_MODELS and isinstance(
        model.model_path, (str, Path),
    ):
        pin_tabpfn_weights_in_memory(model, task_type)
    if name == "icl" and not getattr(model, "_tabgym_weights_pinned", False):
        pin_tabicl_weights_in_memory(model)


def encode_support_query(frame, feature_ids, support_row_ids, query_row_id):
    """Encode one episode using support rows as the only fitted data.

    Query and unused evaluation rows must not determine category vocabularies or
    numeric preprocessing. An unseen query category gets the explicit -1 code;
    it never changes the representation learned for support categories.
    """

    import pandas as pd

    support = frame.loc[list(support_row_ids), list(feature_ids)].copy()
    query_ids = list(query_row_id) if isinstance(query_row_id, (list, tuple)) else [query_row_id]
    query = frame.loc[query_ids, list(feature_ids)].copy()
    for column in support.columns:
        dtype = support[column].dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            observed = sorted(
                {str(value) for value in support[column] if not pd.isna(value)}
            )
            vocabulary = {value: index for index, value in enumerate(observed)}
            def encode(value):
                return -1 if pd.isna(value) else vocabulary.get(str(value), -1)

            # Mapping a pandas Categorical can preserve CategoricalDtype even
            # when every category is now an integer. The baseline libraries then
            # reject it unless categorical mode is enabled, despite the encoding
            # already being complete, so make the numeric contract explicit.
            support[column] = support[column].map(encode).astype(float)
            query[column] = query[column].map(encode).astype(float)
        else:
            support[column] = (
                pd.to_numeric(support[column], errors="coerce")
                .replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
            )
            query[column] = (
                pd.to_numeric(query[column], errors="coerce")
                .replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
            )
    # Feature names are not part of any baseline's input semantics, while
    # LightGBM/XGBoost reject otherwise valid names containing JSON-special
    # characters. Canonical names keep the exact column order without allowing
    # source naming conventions to turn whole datasets into errors.
    canonical = [f"f{index}" for index in range(len(feature_ids))]
    support.columns = canonical
    query.columns = canonical
    return support, query


def full_train_sample(train_row_ids, table_id: str, max_rows: int) -> list:
    """The train rows a full-dataset fit uses: all of them, or a fixed-seed sample."""

    import hashlib

    import numpy as np

    rows = list(train_row_ids)
    if len(rows) <= max_rows:
        return rows
    seed = int(hashlib.sha256(f"{FULL_TRAIN_SEED}:{table_id}".encode()).hexdigest()[:8], 16)
    picked = np.random.default_rng(seed).choice(len(rows), size=max_rows, replace=False)
    return [rows[index] for index in sorted(picked)]


def read_prediction_cache(directory: Path | None, model: str) -> dict[tuple[str, str], dict]:
    """Full-dataset predictions already made, keyed by (table, query row)."""

    cache: dict[tuple[str, str], dict] = {}
    if directory is None or not directory.exists():
        return cache
    for path in sorted(directory.glob(f"*-{model}*.jsonl")):
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    entry = json.loads(line)
                    # An entry from another execution contract (the encoded
                    # frame, say) is another model's prediction, never reused.
                    # An import failure is a fault of the old environment: the
                    # row is scored again.
                    if (entry.get("execution_version") == execution_version(model)
                            and not is_import_failure(entry)):
                        cache[(entry["table_id"], entry["query_row_id"])] = entry
    return cache


def takes_image_embeddings(model: str) -> bool:
    """True if `model` reads image columns as DINOv3 features."""

    return base_model_name(model) in TEXT_EMBEDDED_MODELS


def execution_version(model: str, has_images: bool = False) -> str | None:
    """The execution-contract value this build writes for `model`, if it has one.

    A corpus with image columns adds IMAGE_EMBEDDING_SUFFIX for the models that
    embed images. The cells of the text suites keep their strings.
    """

    contract = BASE_EXECUTION_CONTRACTS.get(model)
    if contract is None:
        return None
    if has_images and takes_image_embeddings(model):
        return contract[1] + IMAGE_EMBEDDING_SUFFIX
    return contract[1]


def use_image_contract() -> None:
    """Make every contract check of this process read the image contract."""

    for model, (field, _) in BASE_EXECUTION_CONTRACTS.items():
        EXECUTION_CONTRACTS[model] = (field, execution_version(model, True))


def score_full_train(episodes, tables, partitions, *, model_name: str, max_rows: int,
                     cache: dict, cache_out: Path | None, shard: tuple[int, int] | None,
                     sidecar_loader=None, preprocessing: str = FULL_TRAIN_PREPROCESSING_VERSION,
                     image_root=None, image_revision=None, on_table=None,
                     upstream_tables=frozenset(), corpus_label_names=None):
    """Fit once per task on its train split and predict every query row it is asked for.

    Returns one record per episode, in episode order, with the same fields a
    few-shot record carries. Tables outside this process's shard are skipped
    (their episodes are not returned), so shards only fill the cache; a run
    without a shard writes the cell's artifact from the cache.

    With `sidecar_loader` (table_id -> (features, target) or None) the fit
    uses the task's whole train split from the corpus's full-train sidecar,
    stacked over the pool's query rows; a table without a sidecar is an error
    on every query row, never a silent fall back to the pool.

    `on_table(position, tables, failed)` gets a call after each table of this
    process, so a caller can show the progress of the fits.

    Class names of a table in `label_corrections.LABEL_CORRECTIONS`: the cache
    holds its predictions under the corrected names, with `label_names` set to
    the correction version, and an entry without that mark is fitted again.
    `corpus_label_names` is the correction version that the corpus's task and
    sidecar files carry (`full_train_label_names`); a corrected table in a
    corpus without one is an error. A table in `upstream_tables` resolves its
    episodes with the upstream names (`align_tables_to_episodes`): its fit
    labels are corrected first, and its records get the upstream names, as
    its gold labels have, for `label_corrections rename-baselines`.
    """

    from tabgym.data.label_corrections import CORRECTION_VERSION, corrected, is_corrected_family

    import pandas as pd

    by_table: dict[str, list] = defaultdict(list)
    for episode in episodes:
        by_table[episode.table_id].append(episode)
    ordered = list(by_table)
    if shard is not None:
        index, count = shard
        ordered = [table_id for position, table_id in enumerate(ordered) if position % count == index]
    writer = cache_out.open("a", encoding="utf-8") if cache_out else None
    model_cache: dict[str, object] = {}
    records_by_episode: dict[str, dict] = {}
    try:
        for position, table_id in enumerate(ordered, start=1):
            group = by_table[table_id]
            table = tables.get(table_id)
            family = table.source_family_id if table is not None else None
            renamed = bool(family) and is_corrected_family(family)
            missing = sorted(q for q in {e.query_row_id for e in group}
                             if (table_id, q) not in cache
                             or (renamed and cache[(table_id, q)].get("label_names") != CORRECTION_VERSION))
            if missing:
                started = time.time()
                table = tables.get(table_id)
                first = group[0]
                task_type = first.task_type.value
                entries: dict[str, dict] = {}
                try:
                    if table is None:
                        raise KeyError(f"table {table_id} not loaded")
                    if table_id not in partitions:
                        raise KeyError(f"table {table_id} has no train/test partition")
                    ensure_model_supports_task(model_name, task_type)
                    if renamed and corpus_label_names != CORRECTION_VERSION:
                        raise ValueError(
                            f"the corpus files do not declare the class names of {family} "
                            f"(no label-correction-{CORRECTION_VERSION}.json next to the manifest)")
                    features, target = table.features, table.target
                    if renamed and table_id in upstream_tables:
                        # The pool rows carry the episodes' upstream names; the fit
                        # and the cache use the corrected names, as the sidecar does.
                        target = target.map(lambda value: corrected(family, value)
                                            if isinstance(value, str) else value)
                    train_pool = partitions[table_id][0]
                    if sidecar_loader is not None:
                        sidecar = sidecar_loader(table_id)
                        if sidecar is None:
                            raise KeyError(f"table {table_id} has no full-train sidecar")
                        side_features, side_target = sidecar
                        features = pd.concat([side_features, table.features.loc[missing]])
                        target = pd.concat([side_target, table.target.loc[missing]])
                        train_pool = list(side_features.index)
                    train_ids = full_train_sample(train_pool, table_id, max_rows)
                    x_train, x_query = features_for(
                        model_name, features, first.feature_ids, train_ids, missing,
                        image_root=image_root,
                    )
                    key = f"{model_name}:{task_type}"
                    model = model_cache.get(key) or build_model(model_name, FULL_TRAIN_SEED, task_type)
                    model_cache[key] = model
                    if task_type == "regression":
                        fit_and_pin_weights(model_name, model, x_train,
                                            target.loc[train_ids].astype(float), task_type)
                        for query_id, value in zip(missing, model.predict(x_query)):
                            entries[query_id] = {"prediction": float(value)}
                    else:
                        labels = target.loc[train_ids].astype(str)
                        classes = sorted(labels.unique())
                        to_code = {label: code for code, label in enumerate(classes)}
                        fit_and_pin_weights(model_name, model, x_train, labels.map(to_code), task_type)
                        raw = model.predict_proba(x_query)
                        order = [int(code) for code in getattr(model, "classes_", range(len(classes)))]
                        for query_id, values in zip(missing, raw):
                            probabilities = {classes[code]: float(v) for code, v in zip(order, values)
                                             if code < len(classes)}
                            entries[query_id] = {
                                "prediction": max(probabilities, key=probabilities.get),
                                "probabilities": probabilities, "support_classes": classes,
                            }
                    for query_id in missing:
                        entries[query_id]["full_train_rows"] = len(train_ids)
                        if renamed:
                            entries[query_id]["label_names"] = CORRECTION_VERSION
                except ImportError:
                    # A missing package is a fault of the environment: stop the cell.
                    raise
                except Exception as error:
                    message = f"{type(error).__name__}: {str(error)[:160]}"
                    entries = {query_id: {"error": message} for query_id in missing}
                for query_id, entry in entries.items():
                    entry.update({"table_id": table_id, "query_row_id": query_id,
                                  "execution_version": execution_version(model_name)})
                    cache[(table_id, query_id)] = entry
                    if writer:
                        writer.write(json.dumps(entry, separators=(",", ":")) + "\n")
                if writer:
                    writer.flush()
                print(f"  [{position}/{len(ordered)}] {table_id}: {len(missing)} queries in "
                      f"{time.time() - started:.1f}s"
                      + (f" ERROR {next(iter(entries.values()))['error']}"
                         if "error" in next(iter(entries.values()), {}) else ""), flush=True)
            if on_table is not None:
                failed = sum("error" in cache[(table_id, q)] for q in {e.query_row_id for e in group})
                on_table(position, len(ordered), failed)
            for episode in group:
                entry = cache[(table_id, episode.query_row_id)]
                if renamed and table_id in upstream_tables and "error" not in entry \
                        and episode.task_type.value == "classification":
                    # The cached names are the corrected ones; the gold labels of
                    # these episodes are upstream names (each rename is its own inverse).
                    entry = {**entry,
                             "prediction": corrected(family, entry["prediction"]),
                             "probabilities": {corrected(family, k): v for k, v in entry["probabilities"].items()},
                             "support_classes": [corrected(family, c) for c in entry["support_classes"]]}
                table = tables.get(table_id)
                record = {
                    "episode_id": episode.episode_id, "table_id": table_id,
                    "task_type": episode.task_type.value, "model": model_name,
                    "support_size": len(episode.support_row_ids),
                    "preprocessing_version": preprocessing,
                    "full_train_rows": entry.get("full_train_rows"),
                }
                contract = EXECUTION_CONTRACTS.get(model_name)
                if contract is not None:
                    record[contract[0]] = contract[1]
                if image_revision:
                    record["image_embedding_revision"] = image_revision
                if "error" in entry:
                    record["error"] = entry["error"]
                elif episode.task_type.value == "regression":
                    record.update({
                        "prediction": entry["prediction"],
                        "gold": float(table.target.loc[episode.query_row_id]),
                        "regression_scale": (float(episode.regression_scale)
                                             if episode.regression_scale else None),
                    })
                else:
                    gold = str(table.target.loc[episode.query_row_id])
                    record.update({
                        "prediction": entry["prediction"], "gold": gold,
                        "correct": entry["prediction"] == gold,
                        "probabilities": entry["probabilities"],
                        "support_classes": entry["support_classes"],
                    })
                records_by_episode[episode.episode_id] = record
    finally:
        if writer:
            writer.close()
    return [records_by_episode[e.episode_id] for e in episodes if e.episode_id in records_by_episode]


def full_train_run_identity(model_name: str, contract: str) -> dict:
    """The contracts that key the W&B run of one artifact."""

    identity = {"preprocessing_version": contract}
    if (execution := EXECUTION_CONTRACTS.get(model_name)) is not None:
        identity[execution[0]] = execution[1]
    return identity


def _select_rows(frame, feature_ids, support_row_ids, query_row_id):
    query_ids = list(query_row_id) if isinstance(query_row_id, (list, tuple)) else [query_row_id]
    support = frame.loc[list(support_row_ids), list(feature_ids)].copy()
    query = frame.loc[query_ids, list(feature_ids)].copy()
    # Feature names are not part of any baseline's input semantics, while
    # LightGBM/XGBoost reject otherwise valid names containing JSON-special
    # characters. Canonical names keep the exact column order.
    canonical = [f"f{index}" for index in range(len(feature_ids))]
    support.columns = canonical
    query.columns = canonical
    return support, query


def _is_textual(dtype) -> bool:
    import pandas as pd

    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


def raw_support_query(frame, feature_ids, support_row_ids, query_row_id, *,
                      text_dtype: str | None = None):
    """The support and query rows as a neural baseline takes them: the raw frame.

    Columns keep their values and dtypes, so the model's own modality detection
    decides what is numeric, categorical, a date or text. With `text_dtype`
    an `object` column is cast to it: TabPFN's text transform reads pandas
    `string`, while TabFM, TabICL and ConTextTab read `object` as is.
    """

    import pandas as pd

    support, query = _select_rows(frame, feature_ids, support_row_ids, query_row_id)
    if text_dtype is not None:
        for column in support.columns:
            if pd.api.types.is_object_dtype(support[column].dtype):
                support[column] = support[column].astype(text_dtype)
                query[column] = query[column].astype(text_dtype)
    return support, query


#: Optional SQLite file that keeps e5 embeddings across processes, so the cells
#: of other models and other k on one box do not embed the same strings again.
#: The stored vectors are the ones the model returns, so a hit gives the same
#: features as a new encode. It is not part of any execution contract.
TEXT_EMBEDDING_CACHE_ENV = "TABGYM_TEXT_EMBEDDING_CACHE"


class _DiskEmbeddingCache:
    """String -> float32 vector of one embedding model in a SQLite file (WAL, shared by processes)."""

    def __init__(self, path: str, model: str) -> None:
        import sqlite3

        self.connection = sqlite3.connect(path, timeout=120)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("CREATE TABLE IF NOT EXISTS vectors "
                                "(model TEXT, text TEXT, vector BLOB, PRIMARY KEY (model, text))")
        self.connection.commit()
        self.model = model

    def get(self, texts):
        import numpy as np

        found = {}
        for start in range(0, len(texts), 500):
            batch = texts[start:start + 500]
            marks = ",".join("?" * len(batch))
            for text, blob in self.connection.execute(
                    f"SELECT text, vector FROM vectors WHERE model = ? AND text IN ({marks})",
                    [self.model, *batch]):
                found[text] = np.frombuffer(blob, dtype=np.float32).copy()
        return found

    def put(self, items) -> None:
        self.connection.executemany(
            "INSERT OR IGNORE INTO vectors VALUES (?, ?, ?)",
            [(self.model, text, vector.astype("float32").tobytes()) for text, vector in items])
        self.connection.commit()


class _TextEmbedder:
    """e5-small-v2 embeddings of strings, cached per process, on the job's device.

    With TABGYM_TEXT_EMBEDDING_CACHE set, a SQLite file also keeps them across
    processes."""

    def __init__(self) -> None:
        self.model = None
        self.cache: dict = {}  # string -> numpy array; numpy is imported lazily
        self.disk = None

    def embed(self, texts):
        import numpy as np

        new = sorted({t for t in texts if t not in self.cache})
        if new and os.environ.get(TEXT_EMBEDDING_CACHE_ENV):
            if self.disk is None:
                self.disk = _DiskEmbeddingCache(os.environ[TEXT_EMBEDDING_CACHE_ENV], TEXT_EMBEDDING_MODEL)
            self.cache.update(self.disk.get(new))
            new = [t for t in new if t not in self.cache]
        if new:
            if self.model is None:
                from sentence_transformers import SentenceTransformer

                # TABGYM_E5_DEVICE (for example "cpu") keeps e5 off a GPU that the
                # process must see for another reason (XGBoost multiclass fits).
                self.model = SentenceTransformer(TEXT_EMBEDDING_MODEL, device=os.environ.get("TABGYM_E5_DEVICE") or None)
            vectors = self.model.encode(new, normalize_embeddings=True, batch_size=256,
                                        show_progress_bar=False)
            for text, vector in zip(new, vectors, strict=True):
                self.cache[text] = np.asarray(vector, dtype=np.float32)
            if self.disk is not None:
                self.disk.put((text, self.cache[text]) for text in new)
        if not texts:
            return np.zeros((0, TEXT_EMBEDDING_DIM), np.float32)
        return np.stack([self.cache[t] for t in texts])


TEXT_EMBEDDER = _TextEmbedder()
#: (id(frame), column) -> (frame, is text). The frame is held so its id is not
#: reused by another frame while the answer is cached.
_TEXT_COLUMN_CACHE: dict[tuple[int, str], tuple[object, bool]] = {}


def is_text_column(series) -> bool:
    """`do_benchmark.py`'s text rule on a whole column, minus numbers and dates.

    String cells; at least TEXT_MIN_UNIQUE distinct non-missing values, or a
    distinct ratio of at least TEXT_MIN_UNIQUE_RATIO (`_is_text_feature` in
    `tabgym.preprocessing.feat_types`); and neither mostly numbers nor mostly
    dates, which the raw frame already carries in a form each model handles.
    """

    import pandas as pd

    if not (pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype)):
        return False
    values = series.dropna().astype(str)
    values = values[values.str.strip().ne("")]
    if values.empty:
        return False
    distinct = values.nunique()
    if distinct < TEXT_MIN_DISTINCT:
        return False
    if distinct < TEXT_MIN_UNIQUE and distinct / len(values) < TEXT_MIN_UNIQUE_RATIO:
        return False
    if pd.to_numeric(values, errors="coerce").notna().mean() > 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sample = values.drop_duplicates().head(200)
        dates = pd.to_datetime(sample, errors="coerce", format="mixed")
    return dates.notna().mean() <= 0.9


def text_columns_of(frame, feature_ids, skip=()) -> list[int]:
    """Positions in `feature_ids` of the table's text columns, decided on the whole column.

    A position in `skip` (an image column) is never text: its marker strings
    are distinct and would pass the text rule.
    """

    positions = []
    for index, column in enumerate(feature_ids):
        if index in skip:
            continue
        key = (id(frame), str(column))
        cached = _TEXT_COLUMN_CACHE.get(key)
        if cached is None or cached[0] is not frame:
            cached = (frame, is_text_column(frame[column]))
            _TEXT_COLUMN_CACHE[key] = cached
        if cached[1]:
            positions.append(index)
    return positions


def text_passages(column_name: str, cells) -> list[str]:
    """Upstream's e5 input for a column's cells: `passage: <column>: <value>`, a missing cell "nan"."""

    import pandas as pd

    return [f"{TEXT_PASSAGE_PREFIX}{column_name}: {TEXT_MISSING if pd.isna(value) else value}"
            for value in cells.tolist()]


def haar_rotation(width: int, seed) -> "np.ndarray":  # noqa: F821 (numpy is imported in the body)
    """A Haar random orthogonal (width, width) matrix: Q of a Gaussian matrix, signs of diag(R) fixed."""

    import numpy as np

    gaussian = np.random.default_rng(seed).standard_normal((width, width))
    q, r = np.linalg.qr(gaussian)
    return q * np.sign(np.diag(r))


def rofe_scores(fit_vectors, query_vectors, seed):
    """RoFE's rotated PCA scores of the support and query embeddings.

    The PCA is fitted on the support rows, without whitening, to
    min(ROFE_MAX_WIDTH, n - 1, dimension) components. `seed` seeds the
    rotation. A support of one row has no direction and gives no column.
    """

    import numpy as np
    from sklearn.decomposition import PCA

    width = min(ROFE_MAX_WIDTH, len(fit_vectors) - 1, fit_vectors.shape[1])
    if width < 1:
        return np.zeros((len(fit_vectors), 0), np.float32), np.zeros((len(query_vectors), 0), np.float32)
    pca = PCA(n_components=width, whiten=False, svd_solver="full").fit(fit_vectors)
    rotation = haar_rotation(width, [ROFE_SEED_STREAM, *(int(part) for part in seed)])
    return (pca.transform(fit_vectors) @ rotation).astype(np.float32), \
        (pca.transform(query_vectors) @ rotation).astype(np.float32)


def embed_text_columns(support, query, text_positions, feature_ids=None, rofe=None):
    """Replace each text column by PCA-reduced e5 embeddings fitted on the support rows.

    `feature_ids` gives the columns' own names for the passage prefix; the
    frames carry the canonical `f<i>` names. `rofe`, an (episode seed, pass)
    pair, gives the rotated RoFE scores of that pass (`rofe_scores`) in place
    of the 30 PCA components.
    """

    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA

    from tabgym.core.constants import SEED

    if not text_positions:
        return support, query
    support_parts, query_parts = [support], [query]
    drop = []
    for position in text_positions:
        column = f"f{position}"
        name = str(feature_ids[position]) if feature_ids is not None else column
        drop.append(column)
        fit_vectors = TEXT_EMBEDDER.embed(text_passages(name, support[column]))
        query_vectors = TEXT_EMBEDDER.embed(text_passages(name, query[column]))
        if rofe is not None:
            reduced = rofe_scores(fit_vectors, query_vectors, (*rofe, position))
        else:
            components = min(TEXT_PCA_COMPONENTS, len(fit_vectors), TEXT_EMBEDDING_DIM)
            pca = PCA(n_components=components, random_state=SEED).fit(fit_vectors)
            reduced = (pca.transform(fit_vectors), pca.transform(query_vectors))
        for frame, vectors, parts in ((support, reduced[0], support_parts), (query, reduced[1], query_parts)):
            parts.append(pd.DataFrame(np.asarray(vectors, np.float32), index=frame.index,
                                      columns=[f"{column}_e5_{i}" for i in range(vectors.shape[1])]))
    support = pd.concat(support_parts, axis=1).drop(columns=drop)
    query = pd.concat(query_parts, axis=1).drop(columns=drop)
    return support, query


class _ImageEmbedder:
    """The precomputed DINOv3-S embeddings of a corpus, read once per corpus directory."""

    def __init__(self) -> None:
        self.tables: dict[str, tuple[dict, dict]] = {}

    def corpus_tables(self, image_root):
        from tabgym.data.image_embeddings import read_embeddings

        corpus_dir = str(Path(image_root).resolve().parent)
        if corpus_dir not in self.tables:
            self.tables[corpus_dir] = read_embeddings(corpus_dir)
        return self.tables[corpus_dir]

    def revision(self, image_root) -> str:
        return self.corpus_tables(image_root)[1]["revision"]

    def embed(self, shas, image_root):
        """One row per sha16 in `shas`; raise KeyError naming the sha16s the file lacks."""

        import numpy as np

        vectors = self.corpus_tables(image_root)[0]
        missing = [sha for sha in shas if sha not in vectors]
        if missing:
            raise KeyError(f"{len(missing)} image(s) have no embedding, first {missing[0]}; "
                           f"rerun tabgym.data.image_embeddings for the corpus")
        return np.stack([vectors[sha] for sha in shas])


IMAGE_EMBEDDER = _ImageEmbedder()
_IMAGE_COLUMN_CACHE: dict[int, tuple[object, list[str]]] = {}


def image_positions_of(frame, feature_ids) -> list[int]:
    """Positions in `feature_ids` of the table's image columns, decided on the whole column."""

    from tabgym.data.images import image_columns

    cached = _IMAGE_COLUMN_CACHE.get(id(frame))
    if cached is None or cached[0] is not frame:
        cached = (frame, [str(column) for column in image_columns(frame)])
        _IMAGE_COLUMN_CACHE[id(frame)] = cached
    names = set(cached[1])
    return [index for index, column in enumerate(feature_ids) if str(column) in names]


def embed_image_columns(support, query, image_positions, image_root, feature_ids=None):
    """Replace each image column by PCA-reduced DINOv3 features fitted on the support rows.

    A missing cell takes the support mean of its feature, so it adds nothing
    after the scaler. `feature_ids` is accepted for symmetry with
    `embed_text_columns`; the frames carry the canonical `f<i>` names.
    """

    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from tabgym.data.images import image_ref_sha
    from tabgym.core.constants import SEED

    if not image_positions:
        return support, query
    support_parts, query_parts = [support], [query]
    drop = []

    def vectors_of(cells, width):
        shas = [image_ref_sha(value) for value in cells.tolist()]
        have = [i for i, sha in enumerate(shas) if sha]
        found = IMAGE_EMBEDDER.embed([shas[i] for i in have], image_root) if have else None
        width = found.shape[1] if found is not None else width
        out = np.full((len(shas), width), np.nan, np.float32)
        if found is not None:
            out[have] = found
        return out

    for position in image_positions:
        column = f"f{position}"
        drop.append(column)
        fit_vectors = vectors_of(support[column], 0)
        if not np.isfinite(fit_vectors).any():
            raise ValueError(f"no support row has an image in column {column}")
        query_vectors = vectors_of(query[column], fit_vectors.shape[1])
        mean = np.nanmean(fit_vectors, axis=0)
        fit_vectors = np.where(np.isnan(fit_vectors), mean, fit_vectors)
        query_vectors = np.where(np.isnan(query_vectors), mean, query_vectors)
        scaler = StandardScaler().fit(fit_vectors)
        components = min(IMAGE_PCA_COMPONENTS, len(fit_vectors), fit_vectors.shape[1])
        pca = PCA(n_components=components, random_state=SEED).fit(scaler.transform(fit_vectors))
        for frame, vectors, parts in ((support, fit_vectors, support_parts), (query, query_vectors, query_parts)):
            reduced = pca.transform(scaler.transform(vectors)).astype(np.float32)
            parts.append(pd.DataFrame(reduced, index=frame.index,
                                      columns=[f"{column}_img_{i}" for i in range(components)]))
    support = pd.concat(support_parts, axis=1).drop(columns=drop)
    query = pd.concat(query_parts, axis=1).drop(columns=drop)
    return support, query


def tabicl_frame(support, query):
    """The raw frame in the dtypes TabICL's own preprocessing handles.

    A column whose support cells are all missing is removed (TabICL's imputer
    would drop it and then misalign its missing-cell mask); a text or
    `category` column becomes `object` with NaN for a missing cell and, where
    it mixes strings and numbers, every value as a string; a date, duration, period or
    bool column becomes its number, as the encoded frame gave it, since
    TabICL's encoder would drop it.
    """

    import numpy as np
    import pandas as pd

    keep = [column for column in support.columns if support[column].notna().any()]
    support, query = support[keep].copy(), query[keep].copy()
    for column in keep:
        dtype = support[column].dtype
        if (isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)):
            # Its encoder takes a column of only strings or only numbers, with
            # NaN (not pd.NA) for a missing cell.
            values = pd.concat([support[column], query[column]]).astype(object)
            present = values[values.notna()]
            mixed = not (present.map(lambda v: isinstance(v, str)).all()
                         or present.map(lambda v: isinstance(v, (int, float))).all())
            for frame in (support, query):
                cells = frame[column].astype(object)
                if mixed:
                    cells = cells.map(lambda v: v if pd.isna(v) else str(v))
                frame[column] = cells.where(cells.notna(), np.nan)
        elif isinstance(dtype, pd.PeriodDtype):
            support[column] = support[column].map(lambda v: float("nan") if pd.isna(v) else float(v.ordinal))
            query[column] = query[column].map(lambda v: float("nan") if pd.isna(v) else float(v.ordinal))
        elif (pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype)
              or pd.api.types.is_bool_dtype(dtype)):
            for frame in (support, query):
                values = frame[column]
                missing = values.isna()
                if not pd.api.types.is_bool_dtype(dtype):
                    values = values.astype("int64")
                frame[column] = values.astype(float).where(~missing)
    return support, query


def kumo_frame(support, query):
    """The TabICL frame with each boolean `object` column as its number.

    A bool column with a missing cell is `object` in pandas, and `tabicl_frame`
    keeps it so because a bool is an int. Kumo Tabular refuses every `object`
    column that is not text, so such a column becomes 0.0/1.0 with NaN for a
    missing cell, as `tabicl_frame` gives a `bool` column. Kumo failed on every
    episode with such a column before, so no prediction that it gave changes.
    """

    import numpy as np
    import pandas as pd

    for column in support.columns:
        if not pd.api.types.is_object_dtype(support[column].dtype):
            continue
        values = pd.concat([support[column], query[column]])
        present = values[values.notna()]
        if present.empty or not present.map(lambda v: isinstance(v, (bool, np.bool_))).all():
            continue
        for frame in (support, query):
            cells = frame[column]
            frame[column] = cells.map(lambda v: float("nan") if pd.isna(v) else float(v)).astype(float)
    return support, query


def tabfm_frame(support, query):
    """The raw frame without the date columns TabFM cannot fit.

    TabFM fills a missing date with the column's support mean, which does not
    exist when every support cell is missing; the integer cast of its calendar
    features then raises. Only such columns are removed, so every episode TabFM
    could already fit gets the same input.
    """

    import pandas as pd

    empty = [column for column in support.columns
             if pd.api.types.is_datetime64_any_dtype(support[column].dtype)
             and support[column].isna().all()]
    if not empty:
        return support, query
    return support.drop(columns=empty), query.drop(columns=empty)


def categorical_support_query(frame, feature_ids, support_row_ids, query_row_id):
    """The support and query rows as a GBDT takes them: native categoricals.

    A string, object or categorical column becomes a pandas `category` whose
    levels are the values observed in the support rows, so the query never
    determines the vocabulary; a query value the support did not show is
    missing, never a code that aliases a support level; a column whose support
    cells are all missing has no level and becomes an all-missing float column.
    Numeric columns are coerced to float with non-finite cells as missing.
    """

    return categoricalize(*_select_rows(frame, feature_ids, support_row_ids, query_row_id))


def categoricalize(support, query):
    """`categorical_support_query` on rows already selected (see it for the rules)."""

    import numpy as np
    import pandas as pd

    for column in support.columns:
        if _is_textual(support[column].dtype):
            observed = sorted({str(v) for v in support[column] if not pd.isna(v)})
            if not observed:
                # No level to split on; XGBoost also refuses an empty vocabulary.
                support[column] = np.nan
                query[column] = np.nan
                continue
            dtype = pd.CategoricalDtype(categories=observed)
            as_text = lambda s: s.map(lambda v: None if pd.isna(v) else str(v))
            support[column] = as_text(support[column]).astype(dtype)
            query[column] = as_text(query[column]).astype(dtype)
        else:
            support[column] = pd.to_numeric(support[column], errors="coerce").astype(float)
            query[column] = pd.to_numeric(query[column], errors="coerce").astype(float)
            support[column] = support[column].replace([np.inf, -np.inf], np.nan)
            query[column] = query[column].replace([np.inf, -np.inf], np.nan)
    return support, query


def linear_frame(support, query):
    """A GBDT frame as a linear model takes it, with every statistic from the support rows.

    A categorical column becomes one indicator per support level, so a query
    value the support did not show is all zeros. A numeric column is imputed
    with its support mean, standardized by the support mean and standard
    deviation (a constant column keeps scale 1), and gets a missing indicator
    when a support cell is missing. A column whose support cells are all
    missing is dropped. A frame with no column left gets one zero column, so
    the model fits the class prior.
    """

    import numpy as np
    import pandas as pd

    fit, apply = {}, {}
    for column in support.columns:
        s, q = support[column], query[column]
        if isinstance(s.dtype, pd.CategoricalDtype):
            for index, level in enumerate(s.cat.categories):
                fit[f"{column}_c{index}"] = (s == level).to_numpy(float)
                apply[f"{column}_c{index}"] = (q == level).to_numpy(float)
            continue
        s, q = s.astype(float), q.astype(float)
        if not s.notna().any():
            continue
        if s.isna().any():
            fit[f"{column}_na"] = s.isna().to_numpy(float)
            apply[f"{column}_na"] = q.isna().to_numpy(float)
        center = float(s.mean())
        scale = float(s.std(ddof=0)) or 1.0
        fit[column] = ((s.fillna(center) - center) / scale).to_numpy(float)
        apply[column] = ((q.fillna(center) - center) / scale).to_numpy(float)
    if not fit:
        fit["bias"] = np.zeros(len(support))
        apply["bias"] = np.zeros(len(query))
    return (pd.DataFrame(fit, index=support.index), pd.DataFrame(apply, index=query.index))


def median_filled_frame(support, query):
    """A GBDT frame with each numeric gap filled by the support median of its column.

    A numeric column whose support cells are all missing is dropped. Categorical
    columns keep their support levels; a missing or unseen query level stays
    missing, which pytabkit encodes as its own value. A frame with no column
    left gets one zero column, so the model fits the target prior.
    """

    import numpy as np
    import pandas as pd

    support, query = support.copy(), query.copy()
    for column in list(support.columns):
        if isinstance(support[column].dtype, pd.CategoricalDtype):
            continue
        if not support[column].notna().any():
            support = support.drop(columns=column)
            query = query.drop(columns=column)
            continue
        median = float(support[column].median())
        support[column] = support[column].fillna(median)
        query[column] = query[column].fillna(median)
    if support.shape[1] == 0:
        support["bias"] = np.zeros(len(support))
        query["bias"] = np.zeros(len(query))
    return support, query


CATBOOST_MISSING = "__missing__"


def catboost_frame(x):
    """A GBDT frame as CatBoost takes it: each categorical as strings.

    CatBoost refuses a missing categorical cell, so it becomes a level of its
    own; a query value outside the support vocabulary was already made missing
    by `categorical_support_query`, so it lands on that same level.
    """

    import pandas as pd

    x = x.copy()
    for column in x.columns:
        if isinstance(x[column].dtype, pd.CategoricalDtype):
            x[column] = x[column].astype(object).where(x[column].notna(), CATBOOST_MISSING).astype(str)
    return x


def catboost_cat_features(x) -> list[int]:
    """The column indices CatBoost fits as categoricals: the string columns."""

    import pandas as pd

    return [i for i, c in enumerate(x.columns) if pd.api.types.is_object_dtype(x[c].dtype)]


def episodes_match_table(table, episodes) -> bool:
    """Whether every episode's row ids name rows carrying the targets it recorded.

    A classification episode stores its query and support labels; a table
    loaded under different row filters numbers its rows differently, and then
    an id names another row (or none) while scoring proceeds on it.
    """

    labels = dict(zip(table.target.index, table.target.astype(str)))
    for episode in episodes:
        ids = [episode.query_row_id, *episode.support_row_ids]
        if any(row_id not in labels for row_id in ids):
            return False
        if episode.task_type.value != "classification":
            continue
        if labels[episode.query_row_id] != episode.query_target:
            return False
        if episode.support_targets and [labels[r] for r in episode.support_row_ids] != \
                list(episode.support_targets):
            return False
    return True


def align_tables_to_episodes(tables, episodes, corpus_manifest, split_manifest, split, upstream=None):
    """Load each table under the row filters its episodes were materialized with.

    A table whose episodes do not resolve is reloaded keeping blank class
    labels, as corpora built before 2026-09-17 were; a table that matches
    neither way is dropped, so its episodes fail as not loaded rather than
    scoring other rows. The id of each table that resolves only under its
    upstream class names goes into the set `upstream`, if given.
    """

    from tabgym.data.t4.tables import t4_table_loader

    by_table: dict[str, list] = {}
    for episode in episodes:
        by_table.setdefault(episode.table_id, []).append(episode)
    stale = [table_id for table_id, table in tables.items()
             if table_id in by_table and not episodes_match_table(table, by_table[table_id])]
    if not stale:
        return tables
    import dataclasses

    subset = dataclasses.replace(
        split_manifest, records=tuple(r for r in split_manifest.records if r.table_id in stale),
    )
    reloaded = {t.table_id: t for t in t4_table_loader(corpus_manifest, keep_blank_labels=True)(
        subset, split=split)}
    aligned = dict(tables)
    for table_id in stale:
        table = reloaded.get(table_id)
        uncorrected = _uncorrected_labels(tables[table_id])
        if table is not None and episodes_match_table(table, by_table[table_id]):
            aligned[table_id] = table
            print(f"  {table_id}: episodes resolve with blank class labels kept", flush=True)
        elif uncorrected is not None and episodes_match_table(uncorrected, by_table[table_id]):
            # The task file carries corrected class names and the frozen source
            # episodes the upstream ones. A fitted baseline sees class codes,
            # not names, so it is scored under the episodes' names and the
            # output renamed afterwards (`label_corrections rename-baselines`),
            # as the cells scored before the correction were.
            aligned[table_id] = uncorrected
            if upstream is not None:
                upstream.add(table_id)
            print(f"  {table_id}: episodes resolve with the upstream class names; "
                  f"run label_corrections rename-baselines on the output", flush=True)
        else:
            del aligned[table_id]
            print(f"  {table_id}: episode rows match no loading of the table; not scored",
                  flush=True)
    return aligned


def full_train_label_names(corpus_manifest) -> str | None:
    """The label-correction version that a corpus's task and sidecar files carry, or None.

    `label_corrections fix-tasks` and the corpus builders write the marker
    `label-correction-<version>.json` next to the manifest.
    """

    from tabgym.data.label_corrections import CORRECTION_VERSION

    marker = Path(corpus_manifest).parent / f"label-correction-{CORRECTION_VERSION}.json"
    return CORRECTION_VERSION if marker.exists() else None


def _uncorrected_labels(table):
    """The table under its upstream class names, or None when none were corrected."""

    import dataclasses

    from tabgym.data.label_corrections import LABEL_CORRECTIONS

    mapping = LABEL_CORRECTIONS.get(table.source_family_id)
    if not mapping:
        return None
    inverse = {new: old for old, new in mapping.items()}
    target = table.target.map(lambda value: inverse.get(value, value) if isinstance(value, str) else value)
    return dataclasses.replace(table, target=target)


def features_for(model_name: str, frame, feature_ids, support_row_ids, query_row_id, image_root=None,
                 rofe=None, support_target=None, table_id=None, task_type=None):
    """The fit and predict inputs a model takes.

    The raw frame for the neural baselines (text as `string` for TabPFN, the
    dtypes its encoder keeps for TabICL and Kumo Tabular),
    support-fitted categoricals for the GBDTs, those categoricals one-hot with
    standardized numbers for logistic regression, those categoricals with
    support-median numbers for RealMLP, and the ordinal encoding for
    anything else. Image columns become DINOv3 features first, for the models
    that embed text; any other model refuses a table with an image column.
    """

    if rofe is not None and model_name not in ROFE_MODELS:
        raise ValueError(f"{model_name} takes no RoFE pass")
    if model_name == "kumo-tlp":
        if image_positions_of(frame, feature_ids):
            raise ValueError("kumo-tlp cannot read image columns")
        from tabgym.benchmark.kumo_tlp import tlp_frames

        return tlp_frames(frame, feature_ids, support_row_ids, query_row_id)
    if model_name in TEXT_INTERFACE_MODELS:
        return text_interface_inputs(model_name, frame, feature_ids, support_row_ids, query_row_id,
                                     support_target, table_id, task_type)
    raw_text = model_name in RAW_TEXT_MODELS
    model_name = base_model_name(model_name)
    images = image_positions_of(frame, feature_ids)
    if images and rofe is not None:
        raise ValueError("RoFE of image columns is not implemented")
    if images:
        if model_name not in TEXT_EMBEDDED_MODELS:
            raise ValueError(f"{model_name} cannot read image columns")
        if image_root is None:
            raise ValueError("a table with image columns needs the corpus image_root")

    def embed_images(support, query):
        return embed_image_columns(support, query, images, image_root, feature_ids)

    text = text_columns_of(frame, feature_ids, skip=images) if model_name in TEXT_EMBEDDED_MODELS else []
    if raw_text:
        text = []
    if model_name in TABPFN_MODELS:
        support, query = raw_support_query(frame, feature_ids, support_row_ids, query_row_id,
                                           text_dtype="string")
        return embed_text_columns(*embed_images(support, query), text, feature_ids, rofe=rofe)
    if model_name in ("icl", "kumo", "causilo", "limix2"):
        support, query = raw_support_query(frame, feature_ids, support_row_ids, query_row_id)
        support, query = tabicl_frame(*embed_text_columns(*embed_images(support, query), text, feature_ids,
                                                          rofe=rofe))
        return kumo_frame(support, query) if model_name == "kumo" else (support, query)
    if model_name in RAW_FRAME_MODELS:
        support, query = raw_support_query(frame, feature_ids, support_row_ids, query_row_id)
        support, query = embed_images(support, query)
        if model_name == "tabfm":
            support, query = tabfm_frame(support, query)
        return embed_text_columns(support, query, text, feature_ids) if model_name in TEXT_EMBEDDED_MODELS else (support, query)
    if model_name in CATEGORICAL_MODELS:
        support, query = _select_rows(frame, feature_ids, support_row_ids, query_row_id)
        support, query = embed_images(support, query)
        support, query = embed_text_columns(support, query, text, feature_ids)
        support, query = categoricalize(support, query)
        if model_name == "cat":
            return catboost_frame(support), catboost_frame(query)
        return support, query
    if model_name == "logreg":
        support, query = _select_rows(frame, feature_ids, support_row_ids, query_row_id)
        support, query = embed_text_columns(*embed_images(support, query), text, feature_ids)
        return linear_frame(*categoricalize(support, query))
    if model_name == "realmlp":
        support, query = _select_rows(frame, feature_ids, support_row_ids, query_row_id)
        support, query = embed_text_columns(*embed_images(support, query), text, feature_ids)
        return median_filled_frame(*categoricalize(support, query))
    return encode_support_query(frame, feature_ids, support_row_ids, query_row_id)


def text_interface_cache_dir(kind: str) -> Path:
    """The cache directory of a GPU stage: `TABGYM_<KIND>_CACHE`, else under the artifact root."""

    root = Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts"))
    return Path(os.environ.get(f"TABGYM_{kind.upper()}_CACHE", root / "text-interface-cache" / kind))


_CASE_CACHES: dict = {}


def text_interface_inputs(model_name, frame, feature_ids, support_row_ids, query_row_id, support_target,
                          table_id, task_type):
    """The fit and predict frames of a model that reads TILE or CASE features.

    TILE and CASE read the rows in the table's own column order with the real
    column names, so each row text is the one their cache holds. Every fit uses
    the support rows only. A row that the cache lacks raises `KeyError`.
    """

    if support_target is None or table_id is None or task_type is None:
        raise ValueError(f"{model_name} needs the support targets, the table id and the task type")
    if image_positions_of(frame, feature_ids):
        raise ValueError(f"{model_name} runs on text suites only")
    queries = list(query_row_id) if isinstance(query_row_id, (list, tuple)) else [query_row_id]
    support_ids = list(support_row_ids)
    if model_name in WRAPPED_TEXT_INTERFACE_MODELS:
        return _gbdt_text_interface_inputs(model_name, frame, feature_ids, support_ids, queries, support_target,
                                           table_id, task_type)
    if model_name == "causilo-tile":
        from tabgym.benchmark.tile_features import TileCache, tile_inputs

        used = set(map(str, feature_ids))
        columns = [c for c in frame.columns if str(c) in used]
        support = frame.loc[support_ids, columns]
        query = frame.loc[queries, columns]
        support.columns = query.columns = [str(c) for c in columns]
        x_support, x_query, info = tile_inputs(support, query, support_target, task_type,
                                               TileCache(text_interface_cache_dir("tile"), table_id))
        x_support.attrs.update(info)
        return x_support, x_query
    from tabgym.benchmark.case_features import CaseCache, case_inputs

    directory = text_interface_cache_dir("case")
    cache = _CASE_CACHES.setdefault(str(directory), CaseCache(directory))
    support_emb = cache.lookup(table_id, support_ids, support_ids)
    query_emb = cache.lookup(table_id, support_ids, queries)
    # The raw columns, as upstream's CaseInterface hands them to the model.
    used = set(map(str, feature_ids))
    columns = [c for c in frame.columns if str(c) in used]
    x_support, x_query = frame.loc[support_ids, columns].copy(), frame.loc[queries, columns].copy()
    x_support.columns = x_query.columns = [str(c) for c in columns]
    return case_inputs(x_support, x_query, support_emb, query_emb)


def _gbdt_text_interface_inputs(model_name, frame, feature_ids, support_ids, queries, support_target, table_id,
                                task_type):
    """The frames of a tuned GBDT, TabPFN v3.5, TabICLv2 or Kumo Tabular with TILE (the TILE frame) or CASE
    (its usual frame plus the CASE columns)."""

    base = base_model_name(model_name)
    if text_interface_kind(model_name) == "tile":
        from tabgym.benchmark.tile_features import TileCache, tile_inputs

        used = set(map(str, feature_ids))
        columns = [c for c in frame.columns if str(c) in used]
        support = frame.loc[support_ids, columns]
        query = frame.loc[queries, columns]
        support.columns = query.columns = [str(c) for c in columns]
        x_support, x_query, info = tile_inputs(support, query, support_target, task_type,
                                               TileCache(text_interface_cache_dir("tile"), table_id))
        x_support, x_query = categoricalize(x_support.copy(), x_query.copy())
        if base == "realmlp":
            x_support, x_query = median_filled_frame(x_support, x_query)
        x_support.attrs.update(info)
    else:
        from tabgym.benchmark.case_features import CaseCache, case_inputs

        directory = text_interface_cache_dir("case")
        cache = _CASE_CACHES.setdefault(str(directory), CaseCache(directory))
        support_emb = cache.lookup(table_id, support_ids, support_ids)
        query_emb = cache.lookup(table_id, support_ids, queries)
        x_support, x_query = features_for(base, frame, feature_ids, support_ids, queries)
        x_support, x_query = case_inputs(x_support, x_query, support_emb, query_emb)
    if base == "cat":
        attrs = dict(x_support.attrs)
        x_support, x_query = catboost_frame(x_support), catboost_frame(x_query)
        x_support.attrs.update(attrs)
    if base == "light":
        # LightGBM refuses JSON characters in a feature name, and TILE names its
        # columns after the table's own; the model does not read the names.
        names = [f"f{i}" for i in range(x_support.shape[1])]
        x_support, x_query = x_support.set_axis(names, axis=1), x_query.set_axis(names, axis=1)
    return x_support, x_query


def mean_pass_probabilities(model_name, model, passes, labels, classes, task_type):
    """The mean class probabilities of the passes and their most probable class."""

    return mean_pass_probability_rows(model_name, model, passes, labels, classes, task_type)[0]


def mean_pass_probability_rows(model_name, model, passes, labels, classes, task_type):
    """The mean class probabilities and the most probable class of each query row of the passes."""

    import numpy as np

    to_code = {label: code for code, label in enumerate(classes)}
    total = None
    for x_support, x_query in passes:
        fit_and_pin_weights(model_name, model, x_support, labels.map(to_code), task_type)
        raw = model.predict_proba(x_query)
        if total is None:
            total = np.zeros((len(raw), len(classes)))
        order = list(getattr(model, "classes_", range(len(classes))))
        for column, code in enumerate(order):
            if int(code) < len(classes):
                total[:, int(code)] += np.asarray(raw)[:, column]
    total /= len(passes)
    return [(classes[int(row.argmax())], {label: float(row[i]) for i, label in enumerate(classes)})
            for row in total]


def _search_record(model) -> dict:
    """The setting that an inner-CV search chose, for the prediction rows."""

    chosen = getattr(model, "chosen", None)
    return {"gbdt_search": chosen} if chosen is not None else {}


def support_set_key(episode, support_row_ids) -> tuple:
    """The identity of the support set of an episode: the episodes with one key share one fit."""

    return (episode.table_id, episode.task_type.value, getattr(episode, "episode_seed", None),
            tuple(support_row_ids), tuple(episode.feature_ids))


def predict_queries(model_name: str, table, episode, support_row_ids, query_row_ids, model_cache,
                    image_root=None) -> list[dict]:
    """The prediction fields of each query row, from one fit on the support set of ``episode``.

    The query rows share the support rows, the feature order and the seed of
    ``episode``. With one query row this is the prediction of one episode.
    """

    y_support = table.target.loc[list(support_row_ids)]
    passes = []
    extra = {}
    if model_name not in CONSTANT_MODELS:
        passes = feature_passes(model_name, table.features, episode, support_row_ids,
                                image_root=image_root, query_row_ids=query_row_ids,
                                support_target=y_support)
        if model_name in ROFE_MODELS:
            extra["rofe_passes"] = len(passes)
        if text_interface_kind(model_name) == "tile":
            extra["tile_target_encoding"] = passes[0][0].attrs.get("tile_target_encoding")
    count = len(query_row_ids)
    if episode.task_type.value == "regression":
        numeric_targets = y_support.astype(float)
        constant = constant_support_value(numeric_targets)
        if model_name == "median":
            predictions = [support_median(numeric_targets)] * count
        elif model_name == "mean":
            predictions = [support_mean(numeric_targets)] * count
        elif constant is not None:
            # Some legitimate few-shot supports are constant. A fitted
            # intercept-only predictor is exactly that value; libraries such
            # as CatBoost reject the fit instead, so express the well-defined
            # baseline directly.
            predictions = [float(constant)] * count
        else:
            model = acquire_model(model_name, episode, model_cache)
            totals = [0.0] * count
            for x_support, x_query in passes:
                fit_and_pin_weights(model_name, model, x_support, numeric_targets, episode.task_type.value)
                for position, value in enumerate(model.predict(x_query)):
                    totals[position] += float(value)
            predictions = [total / len(passes) for total in totals]
            extra.update(_search_record(model))
        return [{**extra, "prediction": float(value)} for value in predictions]
    labels = y_support.astype(str)
    classes = sorted(labels.unique())
    if model_name == "majority":
        outputs = [majority_vote(y_support, episode.class_choices)] * count
    elif (constant := constant_support_value(labels)) is not None:
        predicted = str(constant)
        outputs = [(predicted, {label: float(label == predicted) for label in episode.class_choices})] * count
    elif model_name == "kumo-tlp":
        (x_support, x_query), = passes
        model = acquire_model(model_name, episode, model_cache)
        probabilities = model.predict_proba(episode.table_id, x_support, labels, x_query)
        # The first class of the highest probability, as numpy's argmax picks it.
        outputs = [(max(line, key=lambda label: (line[label], -classes.index(label))), line)
                   for line in probabilities]
    elif len(passes) > 1:
        model = acquire_model(model_name, episode, model_cache)
        outputs = mean_pass_probability_rows(model_name, model, passes, labels, classes,
                                             episode.task_type.value)
        extra.update(_search_record(model))
    else:
        (x_support, x_query), = passes
        model = acquire_model(model_name, episode, model_cache)
        to_code = {label: code for code, label in enumerate(classes)}
        fit_and_pin_weights(model_name, model, x_support, labels.map(to_code), episode.task_type.value)
        predicted = [classes[int(code)] for code in model.predict(x_query)]
        probabilities = [None] * count
        try:
            raw = model.predict_proba(x_query)
            order = list(getattr(model, "classes_", range(len(classes))))
            probabilities = [{classes[int(code)]: float(value) for code, value in zip(order, line)
                              if int(code) < len(classes)} for line in raw]
        except Exception:
            pass
        outputs = list(zip(predicted, probabilities))
        extra.update(_search_record(model))
    return [{**extra, "prediction": predicted, "probabilities": probabilities, "support_classes": classes}
            for predicted, probabilities in outputs]


def feature_passes(model_name: str, frame, episode, support_row_ids, image_root=None,
                   query_row_ids=None, support_target=None) -> list:
    """The (support, query) inputs of each model pass of one episode.

    One pass for every model but a RoFE model. A RoFE model gets
    ROFE_ROTATIONS passes on a table with a text column and one pass on a
    table without one. ``query_row_ids`` (default: the episode's query row)
    are the rows to predict, which share the episode's support set.
    """

    queries = episode.query_row_id if query_row_ids is None else list(query_row_ids)

    interface = {}
    if model_name in TEXT_INTERFACE_MODELS:
        interface = {"support_target": support_target, "table_id": episode.table_id,
                     "task_type": episode.task_type.value}

    def inputs(rofe=None):
        return features_for(model_name, frame, episode.feature_ids, support_row_ids,
                            queries, image_root=image_root, rofe=rofe, **interface)

    if model_name not in ROFE_MODELS:
        return [inputs()]
    if not text_columns_of(frame, episode.feature_ids, skip=image_positions_of(frame, episode.feature_ids)):
        return [inputs()]
    return [inputs((episode.episode_seed, rotation)) for rotation in range(ROFE_ROTATIONS)]


SHARD_OUTPUT = re.compile(r"^(?P<cell>.+)\.shard(?P<index>\d+)of(?P<count>\d+)\.json$")


def shard_cell_finished(out: Path) -> str | None:
    """The finished form of the cell of a shard output, if one exists; else None.

    One cell can be scored in another shard layout (an Cluster array writes four
    shards, a box lane one), so the claim on this output file does not see it.
    The cell is finished if its merged artifact (`<dir>/../<cell>.json`) or
    shards that cover it (any mix of shard counts) exist on this host or in the
    box-a index of finished results.
    """

    match = SHARD_OUTPUT.match(out.name)
    if match is None or out.parent.name != "shards":
        return None
    from tabgym.core.finished_index import INDEX_NAME, artifact_root, read_index, relative_path

    cell, directory = match["cell"], out.parent
    names = {path.name for path in directory.glob(f"{glob.escape(cell)}.shard*of*.json")}
    merged = directory.parent / f"{cell}.json"
    root = artifact_root()
    relative = relative_path(directory, root)
    if relative is not None:
        indexed = read_index(root / INDEX_NAME)
        if relative_path(merged, root) in indexed:
            return str(merged)
        names |= {key.rpartition("/")[2] for key in indexed if key.rpartition("/")[0] == relative}
    if merged.exists():
        return str(merged)
    from fractions import Fraction

    # Shard I of N holds the episodes from I/N to (I+1)/N of the cell; the
    # shards may mix counts. The cell is finished when they reach from 0 to 1.
    stops: dict[Fraction, set[Fraction]] = defaultdict(set)
    for name in names:
        other = SHARD_OUTPUT.match(name)
        if other and other["cell"] == cell:
            index, count = int(other["index"]), int(other["count"])
            stops[Fraction(index, count)].add(Fraction(index + 1, count))
    reached, frontier = {Fraction(0)}, [Fraction(0)]
    while frontier:
        for stop in stops.get(frontier.pop(), ()):
            if stop not in reached:
                reached.add(stop)
                frontier.append(stop)
    return f"shards that cover the cell in {directory}" if Fraction(1) in reached else None


def main() -> int:
    """Score one cell; release its cross-host claim however the run ends."""

    claims: list = []
    try:
        return _main(claims)
    finally:
        for claim in claims:
            claim.release()


def _main(claims: list) -> int:
    # Column-type checks here (is_text_column) and in the models (TabFM's date
    # detection) call pd.to_numeric on raw string columns.
    guard_pandas_to_numeric()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, help="source episode directory")
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--force", action="store_true",
        help="rescore even when --out already holds this exact run, which a "
             "requeued job would otherwise reproduce from the beginning",
    )
    parser.add_argument(
        "--mask-numeric-features", action="store_true",
        help="clear every numeric feature cell before fitting, by the same rule the "
             "renderer's mask_numeric_values uses: the baselines' side of the "
             "numbers-masked arm, since a baseline reads the frame and not the prompt",
    )
    parser.add_argument(
        "--mask-text-features", action="store_true",
        help="clear every string feature cell before fitting, by the same rule the "
             "renderer's mask_text_values uses: the baselines' side of the "
             "text-masked arm",
    )
    parser.add_argument(
        "--corpus-manifest", default=None,
        help="packaged corpus manifest; without it tables are resolved through "
             "the registry, which a packaged corpus is not in",
    )
    parser.add_argument(
        "--realized-support", default=None, metavar="RENDERED_DIR",
        help="fit on the support rows the rendered corpus at RENDERED_DIR kept in each "
             "prompt instead of the source episode's full support list, so the baseline "
             "sees exactly what the language model saw",
    )
    parser.add_argument(
        "--reuse-full-support", default=None, metavar="ARTIFACT",
        help="with --realized-support: take over this full-support artifact's predictions "
             "for every episode whose prompt kept all its support rows, and fit only the "
             "truncated ones",
    )
    parser.add_argument(
        "--full-train", action="store_true",
        help="fit once per task on its whole train split (up to --full-train-max-rows, a "
             "fixed-seed sample) and predict each episode's query row: the full-dataset "
             "reference, recorded as its own model. Needs --corpus-manifest",
    )
    parser.add_argument("--full-train-max-rows", type=int, default=FULL_TRAIN_MAX_ROWS)
    parser.add_argument(
        "--full-train-split", action="store_true",
        help="with --full-train: fit on the task's whole upstream train split from the "
             "corpus's full-train sidecar (full-train.json) instead of its train pool")
    parser.add_argument(
        "--prediction-cache", default=None, metavar="DIR",
        help="with --full-train: reuse and extend the (table, query row) predictions in DIR, "
             "so one fit per task serves every support size's cell",
    )
    parser.add_argument(
        "--table-shard", default=None, metavar="I/N",
        help="with --full-train: fit only every N-th task starting at I and write only the "
             "cache; run once more without it to write the cell",
    )
    parser.add_argument("--task-type", choices=("classification", "regression"), default=None,
                        help="score only this task type's episodes")
    parser.add_argument("--text-tables-only", action="store_true",
                        help="score only the episodes of text tables (tabgym.data.text_tables): the "
                             "BeyondArena cells of the TILE and CASE models")
    parser.add_argument(
        "--episode-shard", default=None, metavar="I/N",
        help="score only the I-th of N contiguous blocks of the cell's episodes, so a "
             "CPU-bound cell runs as N processes; tools/merge_episode_baseline_shards.py "
             "joins the N artifacts into the cell's",
    )
    parser.add_argument(
        "--rescore-errors", action="store_true",
        help="score again only the failed episodes of the finished artifact at --out "
             "and keep its other predictions; each failed row finds its episode by id. "
             "A resume continues a prefix only",
    )
    add_tracking_arguments(parser)
    args = parser.parse_args()
    if args.rescore_errors and (args.full_train or args.realized_support or args.episode_shard or args.force):
        parser.error("--rescore-errors goes with a plain whole-cell run only")
    if args.full_train and not args.corpus_manifest:
        parser.error("--full-train needs --corpus-manifest for the train/test partition")
    if (args.prediction_cache or args.table_shard) and not args.full_train:
        parser.error("--prediction-cache and --table-shard go with --full-train")
    if args.full_train_split and not args.full_train:
        parser.error("--full-train-split goes with --full-train")
    if args.reuse_full_support and not args.realized_support:
        parser.error("--reuse-full-support needs --realized-support")

    from tabgym.core.artifacts import load_typed_json, write_json_atomic
    from tabgym.data.materialize import iter_source_episodes
    from tabgym.core.manifests import TableSplitManifest

    split_manifest = load_typed_json(args.split_manifest, TableSplitManifest.from_dict)

    # Before the tables, which are the expensive part of a start: a requeued job
    # that already produced this artifact has nothing left to do.
    episodes = list(iter_source_episodes(args.episodes))
    if args.task_type:
        episodes = [e for e in episodes if e.task_type.value == args.task_type]
    if args.text_tables_only:
        from tabgym.data.text_tables import text_table_episodes

        episodes = text_table_episodes(episodes)
    if args.limit:
        episodes = episodes[: args.limit]
    shard = None
    if args.episode_shard:
        index, count = (int(part) for part in args.episode_shard.split("/"))
        if not 0 <= index < count:
            parser.error(f"--episode-shard {args.episode_shard}: need 0 <= I < N")
        bounds = [len(episodes) * position // count for position in range(count + 1)]
        shard = {"index": index, "count": count, "start": bounds[index],
                 "stop": bounds[index + 1], "cell_episodes": len(episodes)}
        episodes = episodes[bounds[index]:bounds[index + 1]]
    out = Path(args.out)
    contract = preprocessing_version(
        args.mask_numeric_features, args.mask_text_features, bool(args.realized_support),
        full_train=args.full_train, full_train_split=args.full_train_split,
    )
    realized: dict[str, int] | None = None
    rendered_manifest_id = None
    if args.realized_support:
        realized, rendered_manifest_id = load_realized_support(args.realized_support)
        missing = [episode.episode_id for episode in episodes if episode.episode_id not in realized]
        if missing:
            raise SystemExit(
                f"{len(missing)} episodes have no rendered record under "
                f"{args.realized_support} (first: {missing[0]}); the rendered corpus "
                f"is not this episode corpus"
            )
        truncated = sum(realized[e.episode_id] < len(e.support_row_ids) for e in episodes)
        print(f"realized support from {rendered_manifest_id}: {truncated}/{len(episodes)} "
              f"episodes truncated", flush=True)
    image_root = image_revision = None
    if args.corpus_manifest:
        manifest_data = json.loads(Path(args.corpus_manifest).read_text())
        if manifest_data.get("image_root"):
            image_root = Path(args.corpus_manifest).resolve().parent / manifest_data["image_root"]
            # An image corpus is scored under the image contract, so a text-suite
            # cell never stands in for it.
            use_image_contract()
            image_revision = IMAGE_EMBEDDER.revision(image_root)
    finished = completed_output_reason(
        out, model=args.model, episodes=episodes,
        split_manifest_id=split_manifest.manifest_id, preprocessing=contract,
    )
    if args.rescore_errors and not finished:
        print(f"{out} holds no finished artifact of this run; --rescore-errors needs one", flush=True)
        return 1
    if finished and not args.force and not args.rescore_errors:
        print(f"{out} already holds {finished}; pass --force to score it again", flush=True)
        return 0
    # Another process may score this output now, or another host may have
    # finished it: the guard checks this host, the box-a index and Cluster, and
    # the claim tells the other hosts. A table-shard fit of a full-train cell
    # shares --out with its sibling shards and writes only the cache.
    if not args.table_shard:
        from tabgym.benchmark.cell_claim import CellClaim

        whole = None if args.force or args.rescore_errors else shard_cell_finished(out)
        if whole:
            print(f"{out}: the cell is finished as {whole}; pass --force to score it again", flush=True)
            return 0
        claim = CellClaim(out)
        if not claim.take(check=not (args.force or args.rescore_errors)):
            return 0
        claims.append(claim)

    print("loading tables ...", flush=True)
    # A packaged corpus has no registry entries, so the registry resolver cannot
    # find its tables. The LLM path never notices because it reads rendered
    # prompts; the baselines need the feature frames themselves.
    if args.corpus_manifest:
        from tabgym.data.t4.tables import t4_table_loader

        loader = t4_table_loader(args.corpus_manifest)
    else:
        from tabgym.data.registry_tables import load_manifest_tables

        loader = load_manifest_tables
    tables = {t.table_id: t for t in loader(split_manifest, split=args.split)}
    #: The tables whose episodes resolve only under their upstream class names.
    upstream_tables: set[str] = set()
    if args.corpus_manifest:
        tables = align_tables_to_episodes(tables, episodes, args.corpus_manifest, split_manifest,
                                          args.split, upstream=upstream_tables)
    if args.mask_numeric_features:
        tables = {table_id: mask_numeric_features(table) for table_id, table in tables.items()}
        print(f"masked every numeric feature cell in {len(tables)} tables", flush=True)
    if args.mask_text_features:
        tables = {table_id: mask_text_features(table) for table_id, table in tables.items()}
        print(f"masked every text feature cell in {len(tables)} tables", flush=True)
    print(f"loaded {len(tables)} tables", flush=True)

    print(f"{len(episodes)} episodes to score with {args.model}", flush=True)
    full_rows: list[dict] = []
    if args.full_train:
        cache_dir = Path(args.prediction_cache) if args.prediction_cache else None
        shard = tuple(int(part) for part in args.table_shard.split("/")) if args.table_shard else None
        cache = read_prediction_cache(cache_dir, args.model)
        cache_out = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            suite = Path(args.corpus_manifest).resolve().parent.name
            tag = f"shard{shard[0]}of{shard[1]}" if shard else f"{Path(args.episodes).resolve().parent.name}"
            cache_out = cache_dir / f"{suite}-{args.model}-{tag}.jsonl"
        print(f"{len(cache)} cached full-dataset predictions", flush=True)
        sidecar_loader = None
        if args.full_train_split:
            from tabgym.data.t4.tables import FULL_TRAIN_SIDECAR_FILE, load_full_train_sidecar

            # A sidecar may hold full_train_sample's draw instead of the whole
            # split; it stands for the split only at the cap it was drawn with.
            index = Path(args.corpus_manifest).parent / FULL_TRAIN_SIDECAR_FILE
            cap = json.loads(index.read_text()).get("sample_cap") if index.exists() else None
            if cap is not None and cap != args.full_train_max_rows:
                parser.error(f"{index} holds a {cap}-row draw per task; "
                             f"--full-train-max-rows {args.full_train_max_rows} needs the whole split")

            corpus_entries = {entry["table_id"]: entry for entry in manifest_data["tables"]}
            sidecar_loader = lambda table_id: (
                load_full_train_sidecar(args.corpus_manifest, corpus_entries[table_id])
                if table_id in corpus_entries else None
            )
        # The fits take most of the time of a full-train cell, so its W&B run
        # opens here and logs each table, not after the last fit.
        full_tracker = EpisodeTracker.start(
            args, label=args.model, episode_dir=args.episodes, out=out, total=len(episodes),
            identity=full_train_run_identity(args.model, contract),
            name_suffix=(f"tables{shard[0]}of{shard[1]}" if shard else None),
            variant=("full",),
            config={"scorer": "episode_baselines", "split_manifest_id": split_manifest.manifest_id,
                    "split": args.split, "tables": len(tables), "preprocessing_version": contract,
                    "full_train_max_rows": args.full_train_max_rows},
        )
        fit_failures = 0

        def log_table(position: int, count: int, failed: int) -> None:
            nonlocal fit_failures
            fit_failures += failed
            full_tracker._log({"tables/fitted": position, "tables/fraction": position / count,
                               "queries/failed": fit_failures}, step=position)

        full_rows = score_full_train(
            episodes, tables, getattr(loader, "row_partitions", {}), model_name=args.model,
            max_rows=args.full_train_max_rows, cache=cache, cache_out=cache_out, shard=shard,
            sidecar_loader=sidecar_loader, preprocessing=contract, image_root=image_root,
            upstream_tables=frozenset(upstream_tables),
            corpus_label_names=full_train_label_names(args.corpus_manifest),
            image_revision=image_revision, on_table=log_table,
        )
        if shard is not None:
            print(f"shard {args.table_shard}: {len(full_rows)} episodes' predictions cached", flush=True)
            full_tracker.finish()
            return 0
    reusable: dict[str, dict] = {}
    if args.reuse_full_support:
        reusable = reusable_full_support_rows(
            args.reuse_full_support, model=args.model, episodes=episodes,
            realized=realized, split_manifest_id=split_manifest.manifest_id,
        )
        print(f"reusing {len(reusable)} untruncated full-support predictions from "
              f"{args.reuse_full_support}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(out.suffix + ".partial.jsonl")
    previous_seconds = 0.0
    if args.rescore_errors:
        # The finished artifact stands in for the checkpoint. Its failed rows
        # are scored again in place; a crash loses only those, so they are not
        # checkpointed and the partial file stays untouched.
        finished_payload = json.loads(out.read_text(encoding="utf-8"))
        rows = finished_payload["predictions"]
        # Each failed row finds its episode by id. The other rows need not
        # match the corpus: label_corrections.py gives renamed rows new ids.
        by_id = {episode.episode_id: episode for episode in episodes}
        failed = [position for position, row in enumerate(rows) if "error" in row]
        unknown = [rows[position]["episode_id"] for position in failed
                   if rows[position]["episode_id"] not in by_id]
        if unknown:
            print(f"{len(unknown)} failed rows of {out} are not episodes of {args.episodes} "
                  f"(first: {unknown[0]})", flush=True)
            return 1
        previous_seconds = float(finished_payload.get("elapsed_seconds") or 0.0)
        pending = [(position, by_id[rows[position]["episode_id"]]) for position in failed]
    else:
        rows = full_rows if args.full_train else load_or_quarantine_partial(
            partial, episodes, args.model, contract)
        pending = list(enumerate(episodes[len(rows):], start=len(rows)))
    per_table = defaultdict(int)
    model_cache: dict[str, object] = {}
    for row in rows:
        if "error" not in row:
            per_table[row["table_id"]] += 1
    if args.rescore_errors:
        print(f"rescoring {len(pending)}/{len(episodes)} failed episodes of {out}", flush=True)
    elif rows:
        print(f"resuming after {len(rows)}/{len(episodes)} checkpointed episodes", flush=True)
    started_all = time.time()
    # The run is keyed by the contracts too: a cell rescored under a new
    # execution or preprocessing contract is a new run, never a resumption of
    # the superseded one's history.
    run_identity = full_train_run_identity(args.model, contract)
    tracker = full_tracker if args.full_train else EpisodeTracker.start(
        args, label=args.model, episode_dir=args.episodes, out=out, total=len(episodes),
        identity=run_identity,
        name_suffix=(f"shard{shard['index']}of{shard['count']}" if shard else None),
        config={
            "scorer": "episode_baselines",
            "split_manifest_id": split_manifest.manifest_id,
            "split": args.split,
            "tables": len(tables),
            "preprocessing_version": contract,
            "resumed_from": len(rows),
        },
    )
    # The episodes of one shared support set (EvaluationSamplingConfig.shared_support_sets)
    # have the same seed, support rows and feature order. One fit on that set
    # predicts all of its pending query rows; each episode then takes its row.
    # In a corpus with one draw per episode, every seed differs and no group forms.
    set_groups: dict[tuple, list] = defaultdict(list)
    for _, episode in pending:
        support = episode.support_row_ids
        if realized is not None:
            support = support[: realized[episode.episode_id]]
        if episode.episode_id not in reusable:
            set_groups[support_set_key(episode, support)].append(episode)
    set_results: dict[str, dict] = {}
    with open(os.devnull if args.rescore_errors else partial, "a", encoding="utf-8") as checkpoint:
        for position, episode in pending:
            index = position + 1
            table = tables.get(episode.table_id)
            support_row_ids = episode.support_row_ids
            if realized is not None:
                support_row_ids = support_row_ids[: realized[episode.episode_id]]
            if episode.episode_id in reusable:
                record = {**reusable[episode.episode_id], "preprocessing_version": contract,
                          "realized_support_size": len(support_row_ids),
                          "reused_full_support": True}
                per_table[episode.table_id] += 1
                rows.append(record)
                checkpoint.write(json.dumps(record, separators=(",", ":")) + "\n")
                continue
            record = {
                "episode_id": episode.episode_id, "table_id": episode.table_id,
                "task_type": episode.task_type.value, "model": args.model,
                "support_size": len(episode.support_row_ids),
                "support_set_seed": getattr(episode, "episode_seed", None),
                "preprocessing_version": contract,
            }
            if realized is not None:
                record["realized_support_size"] = len(support_row_ids)
            # Its own name: `contract` is the preprocessing contract every later
            # record and the payload carry, and rebinding it here wrote the
            # execution pair into both from the second episode on.
            execution = EXECUTION_CONTRACTS.get(args.model)
            if execution is not None:
                record[execution[0]] = execution[1]
            if base_model_name(args.model) == "icl" and episode.task_type.value == "regression":
                record[TABICL_REGRESSION_EXECUTION_FIELD] = TABICL_REGRESSION_EXECUTION_VERSION
            if image_revision:
                record["image_embedding_revision"] = image_revision
            try:
                if table is None:
                    raise KeyError(f"table {episode.table_id} not loaded")
                ensure_model_supports_task(args.model, episode.task_type.value)
                if not support_row_ids:
                    raise ValueError(NO_REALIZED_SUPPORT_MESSAGE)
                group = set_groups.pop(support_set_key(episode, support_row_ids), [])
                if len(group) > 1:
                    try:
                        results = predict_queries(args.model, table, group[0], support_row_ids,
                                                  [member.query_row_id for member in group],
                                                  model_cache, image_root)
                        set_results.update({member.episode_id: row for member, row in zip(group, results)})
                    except ImportError:
                        raise
                    except Exception:
                        # Each episode of the set then runs alone and records its own error.
                        pass
                result = set_results.pop(episode.episode_id, None)
                if result is None:
                    result = predict_queries(args.model, table, episode, support_row_ids,
                                             [episode.query_row_id], model_cache, image_root)[0]
                record.update(result)
                if episode.task_type.value == "regression":
                    record.update({
                        "gold": float(table.target.loc[episode.query_row_id]),
                        "regression_scale": (
                            float(episode.regression_scale)
                            if episode.regression_scale else None
                        ),
                    })
                else:
                    record.update({
                        "gold": str(table.target.loc[episode.query_row_id]),
                        "correct": bool(
                            result["prediction"] == str(table.target.loc[episode.query_row_id])
                        ),
                    })
                per_table[episode.table_id] += 1
            except ImportError:
                # A missing package is a fault of the environment, not of the
                # model: stop the cell and keep the checkpoint for a resume.
                raise
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {str(error)[:160]}"
            if args.rescore_errors:
                rows[position] = record
            else:
                rows.append(record)
            checkpoint.write(json.dumps(record, separators=(",", ":")) + "\n")
            if index % 200 == 0:
                checkpoint.flush()
                ok = sum(1 for row in rows if "error" not in row)
                # Report the total prefix; throughput is intentionally omitted on
                # resume because it would mix prior and current wall time.
                print(f"  {index}/{len(episodes)} ok={ok}", flush=True)
                tracker.progress(index, ok=ok, tables=len(per_table))

    ok = [r for r in rows if "error" not in r]
    payload = {
        "format_version": "episode-baselines-v1",
        "preprocessing_version": contract,
        **({"image_embedding_revision": image_revision} if image_revision else {}),
        **{field: (value if args.model == model else None)
           for model, (field, value) in EXECUTION_CONTRACTS.items()},
        "model": args.model,
        "realized_support": (
            {
                "rendered_dir": str(Path(args.realized_support).resolve()),
                "rendered_manifest_id": rendered_manifest_id,
                "reused_full_support_from": (
                    str(Path(args.reuse_full_support).resolve())
                    if args.reuse_full_support else None
                ),
                "reused_episodes": sum(bool(row.get("reused_full_support")) for row in rows),
            }
            if args.realized_support else None
        ),
        "full_train": (
            {"max_rows": args.full_train_max_rows, "seed": FULL_TRAIN_SEED,
             "train_rows": "split" if args.full_train_split else "pool"}
            if args.full_train else None
        ),
        "episode_shard": shard,
        **({"text_tables_only": True} if args.text_tables_only else {}),
        "episode_dir": str(Path(args.episodes).resolve()),
        "split_manifest_id": split_manifest.manifest_id,
        "episode_count": len(rows), "succeeded": len(ok),
        "tables_scored": len(per_table),
        "elapsed_seconds": round(previous_seconds + time.time() - started_all, 1),
        "predictions": rows,
    }
    cls = [r for r in ok if r["task_type"] == "classification"]
    if cls:
        accuracy = sum(r["correct"] for r in cls) / len(cls)
        print(f"  classification accuracy (micro over episodes): {accuracy:.4f}")

    # A model that emits one class for a whole table has not learned anything from
    # the support set; it is predicting the majority. That looks like a legitimate
    # score rather than a failure, so it is surfaced explicitly. LightGBM's default
    # min_child_samples=20 produced exactly this on every TabArena table at K=16.
    by_table: dict[str, set] = defaultdict(set)
    for record in cls:
        by_table[record["table_id"]].add(record["prediction"])
    degenerate = sorted(t for t, values in by_table.items() if len(values) == 1)
    payload["degenerate_tables"] = degenerate
    tracker.summary({
        "episodes": len(rows),
        "succeeded": len(ok),
        "failed": len(rows) - len(ok),
        "tables": len(per_table),
        "elapsed_seconds": payload["elapsed_seconds"],
        "classification_episodes": len(cls),
        "classification_accuracy": (
            sum(r["correct"] for r in cls) / len(cls) if cls else None
        ),
        # A model predicting one constant class per table scores like a fitted
        # one on accuracy, so the share is carried next to it.
        "degenerate_tables": len(degenerate),
        "degenerate_table_share": len(degenerate) / len(by_table) if by_table else None,
        "output": str(out.resolve()),
    })
    tracker.finish()
    if (refusal := import_failure_refusal(rows)) is not None:
        print(refusal, flush=True)
        return 1
    write_json_atomic(out, payload)
    if not args.rescore_errors:
        partial.unlink()
    print(f"\n{args.model}: {len(ok)}/{len(rows)} episodes scored over "
          f"{len(per_table)} tables -> {out}")
    if degenerate and args.model not in CONSTANT_MODELS:
        share = len(degenerate) / max(len(by_table), 1)
        print(f"  WARNING: {len(degenerate)}/{len(by_table)} classification tables "
              f"({share:.0%}) predict a single constant class -- the model is "
              f"returning the majority, not fitting the support set")
        for table in degenerate[:5]:
            print(f"    constant: {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
