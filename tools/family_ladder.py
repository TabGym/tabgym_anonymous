"""The open-weight family ladders: Llama, OLMo, Gemma and Ministral on the k-mix-128 recipe.

Each model gets the recipe of the headline Qwen3.5 runs
(``configs/post_training/qwen35_scale_end_256k_kmix128.json``: the 256k k-mix-128
corpus at the 32k budget, LoRA r=16 on attention and MLP, 256,000 steps, lr
5e-5, the ``validation-kmix-4-32-e5`` pool). Only the weights, the LoRA module
exclusion of the multimodal checkpoints and ``max_length`` change. The corpus
was budgeted with the Qwen3.5 tokenizer, so ``max_length`` comes from the
audit of each family's tokenizer (``tools/family_token_audit.py``,
``results/family-token-audit/<family>-train-kmix128-256k.json``): the
Qwen3.5 value of 35,840 when every episode fits under it, else the longest
episode rounded up to 1,024. Every episode stays, so all runs train on the
same episodes.

    .venv/bin/python tools/family_ladder.py write-configs

``write-wsds-configs`` writes a data-scale ladder for one model of each family
(``WSDS_MODELS``): one run on the rung-ordered 256k corpus
(``classification-256k-kmix128-32k-nested``, ``tools/compose_kmix128_ladder.py``)
with ``corpus_order`` and a WSD-S schedule. Its milestones are the rung ends, so
the annealed checkpoint at step N has trained on the rung of N tables.

    .venv/bin/python tools/family_ladder.py write-wsds-configs
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from tabgym.core.config import ATTENTION_AND_MLP, MULTIMODAL_TOWERS

TEMPLATE = Path("configs/post_training/qwen35_scale_end_256k_kmix128.json")
AUDITS = Path("results/family-token-audit")
QWEN_MAX_LENGTH = 35840


@dataclass(frozen=True)
class Model:
    family: str        # audit file stem: llama, olmo, gemma, ministral
    slug: str          # run, label and unit name part, e.g. gemma4-12b-it
    config_stem: str   # config file stem, e.g. gemma4_12b_it
    name: str
    revision: str
    size: str          # parameter class for cell placement: 1b, 3b, 8b, 12b, 32b, ...
    multimodal: bool = False

    @property
    def config_path(self) -> Path:
        return Path(f"configs/post_training/{self.config_stem}_scale_end_256k_kmix128.json")

    @property
    def run(self) -> str:
        return f"scale-end-v1/runs/tables-256k-kmix128-{self.slug}"

    @property
    def run_name(self) -> str:
        return f"{self.slug}-kmix128-256000-tables-1-epoch"


MODELS = (
    Model("llama", "llama32-1b-instruct", "llama32_1b_instruct", "meta-llama/Llama-3.2-1B-Instruct",
          "9213176726f574b556790deb65791e0c5aa438b6", "1b"),
    Model("llama", "llama32-3b-instruct", "llama32_3b_instruct", "meta-llama/Llama-3.2-3B-Instruct",
          "0cb88a4f764b7a12671c53f0838cd831a0843b95", "3b"),
    Model("llama", "llama31-8b-instruct", "llama31_8b_instruct", "meta-llama/Llama-3.1-8B-Instruct",
          "0e9e39f249a16976918f6564b8830bc894c89659", "8b"),
    Model("olmo", "olmo3-7b-instruct", "olmo3_7b_instruct", "allenai/Olmo-3-7B-Instruct",
          "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "7b"),
    Model("olmo", "olmo3.1-32b-instruct", "olmo3_1_32b_instruct", "allenai/Olmo-3.1-32B-Instruct",
          "ac0587e4a7744a551c059d8cd17ba220bc940dae", "32b"),
    Model("gemma", "gemma4-e2b-it", "gemma4_e2b_it", "google/gemma-4-E2B-it",
          "3e22461f65e89153144f8adb70e3b8c2cc9845a7", "2b", True),
    Model("gemma", "gemma4-e4b-it", "gemma4_e4b_it", "google/gemma-4-E4B-it",
          "ee0ef6023621cff504d758262d4e04895a5af4a2", "4b", True),
    Model("gemma", "gemma4-12b-it", "gemma4_12b_it", "google/gemma-4-12B-it",
          "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7", "12b", True),
    Model("gemma", "gemma4-31b-it", "gemma4_31b_it", "google/gemma-4-31B-it",
          "842da3794eaa0b77d5f08bae87a17459d91ff475", "31b", True),
    Model("ministral", "ministral3-3b-instruct", "ministral3_3b_instruct",
          "mistralai/Ministral-3-3B-Instruct-2512-BF16", "b6d637bef2393152b3da2b2fde72eecdee30557e", "3b", True),
    Model("ministral", "ministral3-8b-instruct", "ministral3_8b_instruct",
          "mistralai/Ministral-3-8B-Instruct-2512-BF16", "f6fae9795746f63c9be8344932f01275f3c63734", "8b", True),
    Model("ministral", "ministral3-14b-instruct", "ministral3_14b_instruct",
          "mistralai/Ministral-3-14B-Instruct-2512-BF16", "3cea74c1ebaf5ce5f5a2553de470e2ceab825142", "14b", True),
    # The small Qwen3.5 sizes, for the WSD-S data-scale ladder only: the template is a Qwen3.5 run.
    Model("qwen", "qwen35-2b", "qwen35_2b", "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", "2b"),
    Model("qwen", "qwen35-4b", "qwen35_4b", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "4b"),
)


WSDS_MODELS = ("llama32-1b-instruct", "llama32-3b-instruct", "llama31-8b-instruct", "olmo3-7b-instruct", "gemma4-12b-it",
               "olmo3.1-32b-instruct", "qwen35-2b", "qwen35-4b")
NESTED_CORPUS = "${TABGYM_ARTIFACT_ROOT}/scale-end-v1/corpora/classification-256k-kmix128-32k-nested"
RUNG_ENDS = (16000, 32000, 64000, 128000, 256000)
WSDS_WARMUP_STEPS = 400


def max_length(family: str) -> int:
    if family == "qwen":
        # The corpus was budgeted with the Qwen3.5 tokenizer.
        return QWEN_MAX_LENGTH
    audit = json.loads((AUDITS / f"{family}-train-kmix128-256k.json").read_text())
    if audit["failures"]:
        raise SystemExit(f"{family}: {audit['failures']} episodes cannot isolate their answers; "
                         f"see {AUDITS}/{family}-train-kmix128-256k.json")
    return max(QWEN_MAX_LENGTH, math.ceil(audit["max"] / 1024) * 1024)


def config_for(model: Model, template: dict) -> dict:
    config = json.loads(json.dumps(template))
    config["base_model_name_or_path"] = model.name
    config["model_revision"] = model.revision
    output = f"${{TABGYM_ARTIFACT_ROOT}}/{model.run}"
    config["output_dir"] = output
    config["sft"]["runtime"]["output_dir"] = output
    config["sft"]["max_length"] = max_length(model.family)
    if model.family != "qwen":
        # A Qwen3.5 model keeps the template's modules, which include its gated-DeltaNet projections.
        adapter = {**config["adapter"], "target_modules": list(ATTENTION_AND_MLP)}
        adapter.pop("exclude_modules", None)
        if model.multimodal:
            adapter["exclude_modules"] = MULTIMODAL_TOWERS
        config["adapter"] = adapter
    if model.family == "gemma":
        # 40 of the 48 layers of Gemma 4 12B are sliding-window layers; see tabgym/core/sliding_flex_attention.py.
        config["sft"]["runtime"]["attn_implementation"] = "sdpa_sliding_flex"
    if model.family == "olmo":
        # 24 of the 32 layers of OLMo 3 7B are sliding-window layers. The kernel is 2.1x faster at 16k tokens.
        config["sft"]["runtime"]["attn_implementation"] = "sdpa_sliding_flex"
    config["wandb"]["run_name"] = model.run_name
    config["wandb"]["tags"] = ["scale-end-v1", "256000-tables", "1-epoch", "schedule-end", "kmix-4-128",
                               "budget-32k", "family-ladder", model.family, model.slug]
    return config


def wsds_config_for(model: Model, template: dict) -> dict:
    config = config_for(model, template)
    config["train_artifact_dir"] = NESTED_CORPUS
    output = f"${{TABGYM_ARTIFACT_ROOT}}/scale-end-v1/runs/tables-256k-kmix128-nested-wsds-{model.slug}"
    config["output_dir"] = output
    runtime = config["sft"]["runtime"]
    runtime["output_dir"] = output
    runtime.update(
        corpus_order=True, lr_scheduler_type="wsd_s", warmup_ratio=0.0,
        wsd_milestones=list(RUNG_ENDS), wsd_decay_fraction=0.1, wsd_warmup_steps=WSDS_WARMUP_STEPS,
        wsd_start_step=0,
    )
    if model.slug == "olmo3-7b-instruct":
        # The OLMo 3 7B run started under sdpa and resumes under the new kernel with its job_id.
        runtime["identity_attn_implementation"] = "sdpa"
    if model.family == "gemma":
        # Float32 base weights under bf16 autocast. In pure bf16 the LoRA gradients of Gemma 4
        # change by up to 100x with the rounding of the attention kernel (6,764 against 68 in
        # float32 on one episode), and the first run collapsed to a constant answer prior.
        runtime["model_dtype"] = "float32"
    config["wandb"]["run_name"] = f"{model.slug}-kmix128-nested-wsds-256000-tables"
    config["wandb"]["tags"] = [t for t in config["wandb"]["tags"] if t != "schedule-end"] + ["wsd-s", "nested-rungs"]
    return config


def write_configs() -> None:
    from tabgym.post_training.job import TrainingJobConfig

    template = json.loads(TEMPLATE.read_text())
    for model in MODELS:
        config = config_for(model, template)
        model.config_path.write_text(json.dumps(config, indent=2) + "\n")
        job = TrainingJobConfig.from_json(model.config_path)
        print(f"{model.config_path}: {job.job_id}, max_length {config['sft']['max_length']}")


def write_wsds_configs() -> None:
    from tabgym.post_training.job import TrainingJobConfig

    template = json.loads(TEMPLATE.read_text())
    for model in (m for m in MODELS if m.slug in WSDS_MODELS):
        path = Path(f"configs/post_training/{model.config_stem}_kmix128_nested_wsds.json")
        if path.exists():
            # A written config is the identity of a run that may be training; the template moves on.
            print(f"{path}: exists, kept")
            continue
        config = wsds_config_for(model, template)
        path.write_text(json.dumps(config, indent=2) + "\n")
        job = TrainingJobConfig.from_json(path)
        print(f"{path}: {job.job_id}, max_length {config['sft']['max_length']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write-configs")
    commands.add_parser("write-wsds-configs")
    args = parser.parse_args()
    if args.command == "write-configs":
        write_configs()
    elif args.command == "write-wsds-configs":
        write_wsds_configs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
