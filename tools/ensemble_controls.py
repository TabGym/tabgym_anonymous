"""Control ensembles: is an LLM a better partner for TabPFN v3.5 than another tabular model?

Ensembles of tabular models help on their own, so a gain of LLM + TabPFN v3.5
over both members says little until it is compared with TabPFN v3.5 plus a
tabular partner. Every ensemble here mixes class probabilities as in
``tools/explorer_ensemble.py``:

    p = w * p_partner + (1 - w) * p_tabpfn

on the same episodes and support rows. The partners are:

- the finetuned LLMs (Qwen 3.5 9B and 27B, SFT on 256k tables, 64k cells);
- the tabular controls TabICL, ConTextTab and tuned CatBoost;
- the 9B LLM on the anonymized and the structural prompt (no names or text),
  which tests whether the gain comes from what the LLM reads;
- Qwen 3.5 9B before SFT (chat template), which tests whether SFT made the LLM
  a useful partner.

Sets of three or more members take equal weights: TabPFN v3.5 + TabICL +
CatBoost, plus ConTextTab (a fourth tabular member) or plus an LLM.

Every member is scored on the episodes of the 9B LLM's plain cell, with its
class list (``class_choices``) and gold label. A member's probabilities are
renormalized over that list. An episode that a member lacks, or whose gold
label differs, is dropped for every member of that (suite, k), so all
comparisons in the report are paired on one episode set.

``python tools/ensemble_controls.py`` writes the per-dataset scores to
``results/ensemble-controls/scores.csv``, the error correlations to
``results/ensemble-controls/correlations.csv`` and the report to
``results/ensemble-controls/summary.md``. The explorer's Blend view rates the
pairs in its joint fit through ``frame_at``.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tools.audit_final_matrix import one_file_per_cell
from tools.explorer_ensemble import BASELINE_ROOTS, INPUTS, ROOT, SHOTS, WEIGHTS, _llm, player

SUITES = ("beyondarena", "strable", "multabench")
TABPFN = "tabpfnv3p5"
NINE_B = "qwen35-9b-scale-end-256000-tables-1-epoch-357a032d"
TWENTY_SEVEN_B = "qwen35-27b-scale-end-256000-tables-1-epoch-01622d40"
UNTRAINED = "qwen3.5-9b-chat-untrained"
LLM_RUNS = {NINE_B: "tables-256k", TWENTY_SEVEN_B: "tables-256k-qwen35-27b"}
EPISODE_LLM_ROOTS = (Path("results/episode-llm"), ROOT / "episode-llm")

#: partner id -> (display name, kind, source). Kinds: "llm" (a run's 64k cell or
#: arm, source is the label suffix), "baseline" (an episode-baselines file, source
#: is its model name), "episode-llm" (an episode-llm file, source is its model).
#: The explorer files the ensemble of each partner as ``ens:<partner id>@<w>``.
PARTNERS = {
    NINE_B: ("Qwen 3.5 9B, SFT on 256k tables", "llm", (NINE_B, "budget64k")),
    TWENTY_SEVEN_B: ("Qwen 3.5 27B, SFT on 256k tables", "llm", (TWENTY_SEVEN_B, "budget64k")),
    "icl": ("TabICL", "baseline", "icl"),
    "ctx": ("ConTextTab", "baseline", "ctx"),
    "cat": ("CatBoost (tuned)", "baseline", "cat-tuned"),
    f"anonymized:{NINE_B}": ("Qwen 3.5 9B 256k, anonymized prompt", "llm", (NINE_B, "anonymized-budget64k")),
    f"structural:{NINE_B}": ("Qwen 3.5 9B 256k, structural prompt", "llm", (NINE_B, "structural-budget64k")),
    UNTRAINED: ("Qwen 3.5 9B before SFT (chat)", "episode-llm", UNTRAINED),
}
#: Partners that are players of the explorer's main fit, so weight 1 is that player.
SOLO_PLAYERS = {NINE_B: NINE_B, TWENTY_SEVEN_B: TWENTY_SEVEN_B, "icl": "icl", "ctx": "ctx", "cat": "cat",
                UNTRAINED: UNTRAINED}
#: Equal-weight sets: name -> members (TabPFN v3.5 is in every set).
SETS = {
    "TabPFN + TabICL + CatBoost": ("icl", "cat"),
    "TabPFN + TabICL + CatBoost + ConTextTab": ("icl", "cat", "ctx"),
    "TabPFN + TabICL + CatBoost + Qwen 9B": ("icl", "cat", NINE_B),
    "TabPFN + TabICL + CatBoost + Qwen 27B": ("icl", "cat", TWENTY_SEVEN_B),
}
GRID = (0.0, *WEIGHTS, 1.0)
OUTPUT = Path("results/ensemble-controls")


def dataset_of(table: str) -> str:
    """The dataset of a table id: ``ba-<name>-s0`` -> ``ba-<name>``, ``st-<name>-f2`` -> ``st-<name>``."""

    head, _, tail = table.rpartition("-")
    return head if tail[:1] in "sf" and tail[1:].isdigit() else table


def _first(paths):
    paths = [path for path in paths if path.exists()]
    return one_file_per_cell(paths)[0] if paths else None


@lru_cache(maxsize=None)
def reference(suite: str, k: int) -> dict:
    """{episode: (table, class_choices, gold_label)} of the 9B LLM's plain 64k cell."""

    rows = _llm(LLM_RUNS[NINE_B], f"{suite}-budget64k", k, f"{suite}-budget64k")
    return {row["episode_id"]: (row["table_id"], tuple(row["class_choices"]), str(row["gold_label"])) for row in rows}


@lru_cache(maxsize=None)
def member(partner: str, suite: str, k: int) -> dict | None:
    """{episode: (gold_label, {label: probability})} of one member, or None when the cell is missing."""

    if partner == TABPFN:
        kind, source = "baseline", TABPFN
    else:
        _, kind, source = PARTNERS[partner]
    if kind == "llm":
        model, suffix = source
        path = INPUTS / "llm" / LLM_RUNS[model] / "evaluations" / f"{suite}-{suffix}" / f"k{k}" / "predictions" / "predictions.jsonl"
        if not path.exists():
            return None
        rows = _llm(LLM_RUNS[model], f"{suite}-{suffix}", k, f"{suite}-{suffix}")
        return {row["episode_id"]: (str(row["gold_label"]), row["probabilities_by_label"]) for row in rows}
    if kind == "baseline":
        path = _first([root / f"{suite}-k{k}-{source}.json" for root in BASELINE_ROOTS])
    else:
        path = _first([root / f"{suite}-budget64k-k{k}-{source}-classification.json" for root in EPISODE_LLM_ROOTS])
    if path is None:
        return None
    return {row["episode_id"]: (str(row["gold"]), row["probabilities"]) for row in json.loads(path.read_text())["predictions"]
            if row.get("task_type") == "classification" and row.get("probabilities")}


@lru_cache(maxsize=None)
def tables(suite: str, k: int, partners: tuple) -> dict[str, dict]:
    """{table: {"gold": (n,), member: (n, classes)}} on the episodes that every member has, with the same gold."""

    ref = reference(suite, k)
    members = {name: member(name, suite, k) for name in (TABPFN, *partners)}
    members = {name: rows for name, rows in members.items() if rows is not None}
    keep = [episode for episode, (_, choices, gold) in ref.items() if gold in choices
            and all(episode in rows and rows[episode][0] == gold for rows in members.values())]
    out: dict[str, dict] = {}
    for episode in keep:
        table, choices, gold = ref[episode]
        entry = out.setdefault(table, {"choices": choices, "gold": [], **{name: [] for name in members}})
        if choices != entry["choices"]:
            raise ValueError(f"{suite} k={k} {table}: class_choices differ between episodes")
        entry["gold"].append(choices.index(gold))
        for name, rows in members.items():
            p = np.array([float(rows[episode][1].get(c, 0.0)) for c in choices])
            entry[name].append(p / p.sum() if p.sum() > 0 else np.full(len(choices), 1 / len(choices)))
    for entry in out.values():
        entry["gold"] = np.array(entry["gold"])
        for name in members:
            entry[name] = np.array(entry[name])
    return out


def scores(probs: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    """ROC AUC (macro one-vs-rest on multiclass) and log loss of one table, as explorer_ensemble scores them."""

    n = probs.shape[1]
    out = {"log_loss": float(-np.mean(np.log(np.clip(probs[np.arange(len(gold)), gold], 1e-12, 1.0))))}
    if n == 2 and len(set(gold)) == 2:
        out["roc_auc"] = float(roc_auc_score(gold == 1, probs[:, 1]))
    elif n > 2 and len(set(gold)) == n:
        out["roc_auc"] = float(roc_auc_score(np.eye(n)[gold], probs, average="macro", multi_class="ovr"))
    return out


def pair_metrics(entries: dict, partner: str, weight: float) -> dict[str, dict]:
    """{table: scores} of TabPFN v3.5 + ``partner`` at ``weight`` on the partner."""

    return {table: scores(weight * e[partner] + (1 - weight) * e[TABPFN], e["gold"])
            for table, e in entries.items() if partner in e}


def analyse() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-dataset scores of every pair, weight and set, and the error correlations with TabPFN v3.5."""

    from tabgym.data.text_tables import is_text_table

    score_rows, corr_rows = [], []
    for suite in SUITES:
        for k in SHOTS:
            entries = tables(suite, k, tuple(PARTNERS))
            present = [p for p in PARTNERS if entries and p in next(iter(entries.values()))]
            missing = sorted(set(PARTNERS) - set(present))
            print(f"{suite} k={k}: {len(entries)} tables, {sum(len(e['gold']) for e in entries.values())} episodes"
                  + (f"; no cell for {', '.join(missing)}" if missing else ""), flush=True)
            for table, e in entries.items():
                base = dict(suite=suite, k=k, table=table, dataset=dataset_of(table))
                for partner in present:
                    for weight in GRID:
                        s = scores(weight * e[partner] + (1 - weight) * e[TABPFN], e["gold"])
                        score_rows.append({**base, "ensemble": partner, "w": weight, **s})
                    # Error = 1 - p(gold); the correlation is taken within the table.
                    a = 1 - e[TABPFN][np.arange(len(e["gold"])), e["gold"]]
                    b = 1 - e[partner][np.arange(len(e["gold"])), e["gold"]]
                    if len(a) > 2 and a.std() > 0 and b.std() > 0:
                        corr_rows.append({**base, "partner": partner, "r": float(np.corrcoef(a, b)[0, 1])})
                for name, others in SETS.items():
                    if all(o in present for o in others):
                        p = (e[TABPFN] + sum(e[o] for o in others)) / (1 + len(others))
                        score_rows.append({**base, "ensemble": f"set:{name}", "w": np.nan, **scores(p, e["gold"])})
    frame = pd.DataFrame(score_rows)
    frame = frame.groupby(["suite", "k", "dataset", "ensemble", "w"], dropna=False)[["roc_auc", "log_loss"]].mean().reset_index()
    frame["text"] = is_text_table(frame["dataset"]).to_numpy()
    corr = pd.DataFrame(corr_rows).groupby(["suite", "k", "dataset", "partner"])["r"].mean().reset_index()
    corr["text"] = is_text_table(corr["dataset"]).to_numpy()
    return frame, corr


def _boot(values: np.ndarray, rng, replicates=2000) -> tuple[float, float]:
    if len(values) < 2:
        return np.nan, np.nan
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def gains(frame: pd.DataFrame, rng) -> pd.DataFrame:
    """Per (scope, k, subset, pair): AUC gain over the better member at w = 0.5 and at a leave-one-dataset-out w.

    The better member is the one with the higher mean AUC over the subset's
    datasets. The interval is a dataset bootstrap of the paired gain. Scopes
    are each suite and ``all`` (the datasets of the three suites together)."""

    frame = frame.dropna(subset=["roc_auc"])
    rows = []
    scopes = [(suite, frame[frame["suite"].eq(suite)]) for suite in SUITES] + [("all", frame)]
    for scope, part in scopes:
        for k, at_k in part.groupby("k"):
            pairs = at_k[at_k["w"].notna()]
            # One dataset set for every pair at this k: the datasets every pair scored.
            wide = pairs.pivot_table(index="dataset", columns=["ensemble", "w"], values="roc_auc")
            wide = wide.dropna()
            text = at_k.drop_duplicates("dataset").set_index("dataset")["text"].reindex(wide.index)
            for subset, mask in (("all", np.ones(len(wide), bool)), ("text", text.to_numpy()), ("no-text", ~text.to_numpy())):
                sub = wide[mask]
                if len(sub) < 3:
                    continue
                for partner in sorted({c[0] for c in sub.columns}):
                    grid = sub[partner]
                    tab, own = grid[0.0], grid[1.0]
                    better = tab if tab.mean() >= own.mean() else own
                    fixed = grid[0.5] - better
                    # Synergy: the ensemble minus the mean of its members' AUCs, which a strength gap does not move.
                    synergy = grid[0.5] - (tab + own) / 2
                    slo, shi = _boot(synergy.to_numpy(), rng)
                    # Leave one dataset out: pick w on the other datasets, apply it to this one.
                    totals = grid.sum(axis=0)
                    loo_w = [((totals - grid.loc[d]) / (len(grid) - 1)).idxmax() for d in grid.index]
                    loo = np.array([grid.loc[d, w] for d, w in zip(grid.index, loo_w)]) - better.to_numpy()
                    lo, hi = _boot(fixed.to_numpy(), rng)
                    llo, lhi = _boot(loo, rng)
                    rows.append(dict(scope=scope, k=k, subset=subset, partner=partner, datasets=len(sub),
                                     tabpfn=tab.mean(), partner_alone=own.mean(), ensemble=grid[0.5].mean(),
                                     gain=fixed.mean(), gain_lo=lo, gain_hi=hi,
                                     synergy=synergy.mean(), synergy_lo=slo, synergy_hi=shi,
                                     loo_gain=loo.mean(), loo_lo=llo, loo_hi=lhi, loo_w_median=float(np.median(loo_w))))
    return pd.DataFrame(rows)


def set_gains(frame: pd.DataFrame, rng) -> pd.DataFrame:
    """Per (scope, k): AUC of each equal-weight set and the change from adding a fourth member."""

    sets = frame[frame["ensemble"].str.startswith("set:")].dropna(subset=["roc_auc"])
    rows = []
    scopes = [(suite, sets[sets["suite"].eq(suite)]) for suite in SUITES] + [("all", sets)]
    base = "set:TabPFN + TabICL + CatBoost"
    for scope, part in scopes:
        for k, at_k in part.groupby("k"):
            wide = at_k.pivot_table(index="dataset", columns="ensemble", values="roc_auc").dropna()
            if base not in wide or len(wide) < 3:
                continue
            for name in wide.columns:
                if name == base:
                    continue
                diff = (wide[name] - wide[base]).to_numpy()
                lo, hi = _boot(diff, rng)
                rows.append(dict(scope=scope, k=k, added=name.removeprefix(f"{base} + ").removeprefix("set:TabPFN + TabICL + CatBoost + "),
                                 datasets=len(wide), base_auc=wide[base].mean(), set_auc=wide[name].mean(),
                                 gain=diff.mean(), gain_lo=lo, gain_hi=hi))
    return pd.DataFrame(rows)


def name(partner: str) -> str:
    return PARTNERS[partner][0] if partner in PARTNERS else partner


def report(frame: pd.DataFrame, corr: pd.DataFrame) -> str:
    rng = np.random.default_rng(20261020)
    g, s = gains(frame, rng), set_gains(frame, rng)
    order = list(PARTNERS)
    fmt = lambda v: f"{v:+.4f}"
    ci = lambda r, a, b: f"[{r[a]:+.4f}, {r[b]:+.4f}]"
    lines = ["# Control ensembles for LLM + TabPFN v3.5", "",
             "Ensemble: p = w * p_partner + (1 - w) * p_TabPFN v3.5, on the same episodes and support rows. "
             "Gain = mean ROC AUC of the ensemble minus that of the better member, over datasets "
             "(macro one-vs-rest AUC on multiclass tables; splits and folds averaged per dataset first). "
             "Every row at one k uses the same datasets and episodes. Intervals: 95%, dataset bootstrap. "
             "LOO w: the weight is picked on the other datasets of the same scope and k.", ""]
    for k in (32, 4, 128):
        at = g[g["k"].eq(k) & g["subset"].eq("all")]
        if at.empty:
            continue
        lines += [f"## Pairs at k = {k}, all datasets", "",
                  "| Scope | Partner | Datasets | TabPFN | Partner | Ensemble w=0.5 | Gain w=0.5 | 95% | Gain LOO w | 95% | median LOO w |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for scope in ("all", *SUITES):
            for _, r in at[at["scope"].eq(scope)].sort_values("partner", key=lambda c: c.map(order.index)).iterrows():
                lines.append(f"| {scope} | {name(r.partner)} | {r.datasets} | {r.tabpfn:.4f} | {r.partner_alone:.4f} | "
                             f"{r.ensemble:.4f} | {fmt(r.gain)} | {ci(r, 'gain_lo', 'gain_hi')} | {fmt(r.loo_gain)} | "
                             f"{ci(r, 'loo_lo', 'loo_hi')} | {r.loo_w_median:.1f} |")
        lines.append("")
    lines += ["## Synergy at w = 0.5 over k, all suites and datasets", "",
              "Synergy = AUC of the 50/50 ensemble minus the mean AUC of its two members. A strength gap between the "
              "members does not change it, so it measures how much the two err on different queries.", "",
              "| Partner | " + " | ".join(f"k={k}" for k in SHOTS) + " |", "|---|" + "---|" * len(SHOTS)]
    at = g[g["scope"].eq("all") & g["subset"].eq("all")]
    for partner in order:
        cells = [at[at["partner"].eq(partner) & at["k"].eq(k)] for k in SHOTS]
        lines.append(f"| {name(partner)} | " + " | ".join(
            f"{fmt(c.iloc[0].synergy)} {ci(c.iloc[0], 'synergy_lo', 'synergy_hi')}" if len(c) else "" for c in cells) + " |")
    lines += ["", "## Synergy at w = 0.5 by table type, all suites", "",
              "| k | Partner | Text datasets | Synergy | 95% | No-text datasets | Synergy | 95% |", "|---|---|---|---|---|---|---|---|"]
    for k in SHOTS:
        at = g[g["scope"].eq("all") & g["k"].eq(k)]
        for partner in order:
            tt = at[at["partner"].eq(partner) & at["subset"].eq("text")]
            nn = at[at["partner"].eq(partner) & at["subset"].eq("no-text")]
            if tt.empty or nn.empty:
                continue
            tt, nn = tt.iloc[0], nn.iloc[0]
            lines.append(f"| {k} | {name(partner)} | {tt.datasets} | {fmt(tt.synergy)} | {ci(tt, 'synergy_lo', 'synergy_hi')} | "
                         f"{nn.datasets} | {fmt(nn.synergy)} | {ci(nn, 'synergy_lo', 'synergy_hi')} |")
    lines += ["", "## Gain at w = 0.5 by table type, all suites", "",
              "| k | Partner | Text datasets | Gain | 95% | No-text datasets | Gain | 95% |", "|---|---|---|---|---|---|---|---|"]
    for k in SHOTS:
        at = g[g["scope"].eq("all") & g["k"].eq(k)]
        for partner in order:
            t = at[at["partner"].eq(partner) & at["subset"].eq("text")]
            n = at[at["partner"].eq(partner) & at["subset"].eq("no-text")]
            if t.empty or n.empty:
                continue
            t, n = t.iloc[0], n.iloc[0]
            lines.append(f"| {k} | {name(partner)} | {t.datasets} | {fmt(t.gain)} | {ci(t, 'gain_lo', 'gain_hi')} | "
                         f"{n.datasets} | {fmt(n.gain)} | {ci(n, 'gain_lo', 'gain_hi')} |")
    lines += ["", "## Gain at w = 0.5 over k, all suites and datasets", "",
              "| Partner | " + " | ".join(f"k={k}" for k in SHOTS) + " |", "|---|" + "---|" * len(SHOTS)]
    at = g[g["scope"].eq("all") & g["subset"].eq("all")]
    for partner in order:
        cells = [at[at["partner"].eq(partner) & at["k"].eq(k)] for k in SHOTS]
        lines.append(f"| {name(partner)} | " + " | ".join(fmt(c.iloc[0].gain) if len(c) else "" for c in cells) + " |")
    lines += ["", "## Adding a fourth member to TabPFN + TabICL + CatBoost (equal weights), all suites", "",
              "| k | Added | Datasets | 3-member AUC | 4-member AUC | Gain | 95% |", "|---|---|---|---|---|---|---|"]
    for _, r in s[s["scope"].eq("all")].sort_values(["k", "added"]).iterrows():
        lines.append(f"| {r.k} | {r.added} | {r.datasets} | {r.base_auc:.4f} | {r.set_auc:.4f} | {fmt(r.gain)} | {ci(r, 'gain_lo', 'gain_hi')} |")
    lines += ["", "## Error correlation with TabPFN v3.5", "",
              "Pearson correlation of the per-query error 1 - p(gold), within each table, averaged per dataset and then over "
              "datasets of all suites. Lower means the partner errs on other queries.", "",
              "| Partner | " + " | ".join(f"k={k}" for k in SHOTS) + " | text, k=32 | no-text, k=32 |", "|---|" + "---|" * (len(SHOTS) + 2)]
    for partner in order:
        c = corr[corr["partner"].eq(partner)]
        if c.empty:
            continue
        by_k = c.groupby("k")["r"].mean()
        k32 = c[c["k"].eq(32)]
        lines.append(f"| {name(partner)} | " + " | ".join(f"{by_k.get(k, np.nan):.3f}" for k in SHOTS)
                     + f" | {k32[k32['text']]['r'].mean():.3f} | {k32[~k32['text']]['r'].mean():.3f} |")
    return "\n".join(lines) + "\n"


# ---- The explorer's Blend view ----

def frame_at(frame: pd.DataFrame, weight: float, partners=None) -> pd.DataFrame:
    """Frame rows of the control pairs at ``weight``, filed as 64k players ``ens:<partner>@<weight>``.

    Each row copies a template row for the same (suite, table, k, metric) and
    replaces the value: the 9B LLM's 64k row for an LLM partner, the
    untrained model's 64k row for it, and TabPFN v3.5's row (relabeled
    ``<suite>-budget64k``) for a tabular partner, so that the explorer folds
    every control in as a 64k player."""

    partners = [p for p in (partners or PARTNERS) if p not in LLM_RUNS]
    parts = []
    for partner in partners:
        kind = PARTNERS[partner][1]
        template, label = (NINE_B, "budget64k") if kind == "llm" else (UNTRAINED, "budget64k") if kind == "episode-llm" else (TABPFN, None)
        values = []
        for suite in SUITES:
            for k in SHOTS:
                entries = tables(suite, k, (partner,))
                if not entries or partner not in next(iter(entries.values())):
                    continue
                values += [(suite, table, k, metric, value) for table, s in pair_metrics(entries, partner, weight).items()
                           for metric, value in s.items()]
        if not values:
            continue
        values = pd.DataFrame(values, columns=["suite", "dataset", "shot", "metric", "new"])
        own = frame[frame["model"].astype(str).eq(template) & frame["metric"].isin(["roc_auc", "log_loss"])]
        own = own[own["benchmark"].isin([f"{s}-{label}" if label else s for s in SUITES])].copy()
        own["suite"] = own["benchmark"].astype(str).str.replace("-budget64k", "", regex=False)
        rows = own.merge(values, on=["suite", "dataset", "shot", "metric"], how="inner")
        rows = rows.assign(value=rows["new"], model=player(partner, weight), benchmark=rows["suite"] + "-budget64k")
        parts.append(rows.drop(columns=["new", "suite"]))
    return pd.concat(parts, ignore_index=True) if parts else frame.iloc[0:0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    frame, corr = analyse()
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "scores.csv", index=False)
    corr.to_csv(args.output / "correlations.csv", index=False)
    (args.output / "summary.md").write_text(report(frame, corr))
    print(f"-> {args.output}/summary.md")


if __name__ == "__main__":
    main()
