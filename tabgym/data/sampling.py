"""Deterministic task-balanced sampling of source episodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping, Sequence

import numpy as np

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.core.ids import stable_id, stable_seed
from tabgym.core.manifests import TableSplitManifest
from tabgym.core.targets import TaskType, regression_reference, render_numeric


@dataclass(frozen=True)
class EpisodeSamplingConfig:
    total_episodes: int
    support_size: int = 32
    #: Optional training curriculum. When populated, source-corpus sampling
    #: cycles through these sizes within each task type; ``support_size`` remains the
    #: backwards-compatible single-size default and is used by evaluation.
    support_sizes: tuple[int, ...] = ()
    #: Relative frequency of each entry in ``support_sizes``. Empty means one
    #: occurrence of every declared size. Integer weights make the deterministic
    #: cycle auditable without duplicating values in ``support_sizes``.
    support_size_weights: tuple[int, ...] = ()
    #: Draw distinct tables for a corpus pass. Scale-ladder SFT enables this so
    #: one epoch means exactly one episode from every frozen training table.
    #: The default preserves replacement sampling for diagnostics that request
    #: more episodes than available tables.
    sample_tables_without_replacement: bool = False
    global_seed: int = 0
    balance_classification_support: bool = True
    permute_features: bool = True
    permute_class_symbols: bool = True
    classification_protocol_id: str = "class-symbol-v1"
    regression_protocol_id: str = "numeric-v1"
    sampling_version: str = "exact-declared-support-v2"

    def validate(self) -> None:
        if self.total_episodes < 1:
            raise ValueError("total_episodes must be positive")
        if not self.sampling_version:
            raise ValueError("sampling_version cannot be empty")
        if self.support_size < 1:
            raise ValueError("support_size must be positive")
        if any(size < 1 for size in self.support_sizes):
            raise ValueError("support_sizes must contain only positive values")
        if len(self.support_sizes) != len(set(self.support_sizes)):
            raise ValueError("support_sizes must not contain duplicates")
        if self.support_size_weights:
            if not self.support_sizes:
                raise ValueError("support_size_weights requires support_sizes")
            if len(self.support_size_weights) != len(self.support_sizes):
                raise ValueError("support_size_weights must align with support_sizes")
            if any(
                isinstance(weight, bool) or not isinstance(weight, int) or weight < 1
                for weight in self.support_size_weights
            ):
                raise ValueError("support_size_weights must contain only positive integers")

    @property
    def effective_support_sizes(self) -> tuple[int, ...]:
        """The deterministic support-size curriculum for source episodes."""

        sizes = self.support_sizes or (self.support_size,)
        weights = self.support_size_weights or (1,) * len(sizes)
        return tuple(
            size
            for size, weight in zip(sizes, weights, strict=True)
            for _ in range(weight)
        )

    @property
    def config_id(self) -> str:
        self.validate()
        return stable_id("episode-config", asdict(self))


@dataclass(frozen=True)
class EvaluationSamplingConfig:
    queries_per_class: int = 32
    regression_queries_per_table: int = 128
    support_size: int = 32
    global_seed: int = 0
    sampling_version: str = "disjoint-query-support-v2"
    #: Smallest number of query rows a class -- or, for regression, the table --
    #: may have and still be evaluated. Below this the table is not scoreable; at
    #: or above it the table is admitted and its query count adapts down to what
    #: is actually available.
    #:
    #: A fixed queries_per_class is what actually excluded tables, not the data:
    #: demanding 32 query rows of every class dropped nine BeyondArena tables and
    #: one LLMTabBench table, one of them missing the bar by a single row. Rare
    #: classes are legitimate evaluation cases, so the requirement adapts instead.
    min_class_rows: int = 16
    #: With 0, each query row gets its own support draw. With N > 0, the sampler
    #: draws N support sets per table and pairs every query row with each set,
    #: so a table has N times as many episodes. The episodes of one set share
    #: the support rows, their order, the feature order and the class symbols,
    #: so their prompts share a prefix that the vLLM prefix cache reuses. The
    #: sets also give a ROC AUC inside each set. The field is not part of the
    #: config id at 0.
    shared_support_sets: int = 0

    def validate(self) -> None:
        if min(self.queries_per_class, self.regression_queries_per_table, self.support_size) < 1:
            raise ValueError("evaluation query and support sizes must be positive")
        if self.min_class_rows < 2:
            raise ValueError("min_class_rows must leave a query and a support row")
        if not self.sampling_version:
            raise ValueError("evaluation sampling version cannot be empty")
        if self.shared_support_sets < 0:
            raise ValueError("shared_support_sets cannot be negative")

    @property
    def config_id(self) -> str:
        self.validate()
        payload = asdict(self)
        if not self.shared_support_sets:
            payload.pop("shared_support_sets")
        return stable_id("evaluation-episode-config", payload)


def _classification_support(
    table: NormalizedTable,
    candidates: list[str],
    count: int,
    rng: np.random.RandomState,
) -> list[str]:
    by_class: dict[str, list[str]] = {}
    # One scalar .loc per candidate dominated large-scale materialization: the
    # 32k T4 corpus performs this over millions of rows. Fetch the aligned target
    # vector once, then preserve the exact candidate order and RNG call sequence
    # of the former loop so episode identities remain unchanged.
    candidate_targets = table.target.loc[candidates].to_numpy()
    for row_id, target in zip(candidates, candidate_targets, strict=True):
        by_class.setdefault(str(target), []).append(row_id)
    for rows in by_class.values():
        rng.shuffle(rows)
    selected: list[str] = []
    classes = sorted(by_class)
    while len(selected) < count:
        progressed = False
        for label in classes:
            if by_class[label]:
                selected.append(by_class[label].pop())
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            break
    return selected


def sample_table_episode(
    table: NormalizedTable,
    *,
    split_manifest_id: str,
    config: EpisodeSamplingConfig,
    episode_index: int,
    query_row_id: str | None = None,
    allowed_support_row_ids: Sequence[str] | None = None,
    support_size: int | None = None,
) -> SourceEpisode:
    config.validate()
    table.validate()
    seed = stable_seed(config.global_seed, table.table_id, episode_index)
    query_rng = np.random.RandomState(stable_seed(seed, "query"))
    support_rng = np.random.RandomState(stable_seed(seed, "support"))
    feature_rng = np.random.RandomState(stable_seed(seed, "features"))
    label_rng = np.random.RandomState(stable_seed(seed, "labels"))

    fixed_query = query_row_id is not None
    query_row_id = query_row_id or table.row_ids[int(query_rng.randint(len(table.row_ids)))]
    if fixed_query and query_row_id not in set(table.row_ids):
        raise ValueError("fixed query row is absent from table")
    if allowed_support_row_ids is None:
        # The table's validated unique row_ids are already the support pool. Do
        # not rebuild two full sets per training table merely to prove that the
        # tuple is equal to itself.
        support_pool = list(table.row_ids)
    else:
        support_pool = [str(row_id) for row_id in allowed_support_row_ids]
        support_set = set(support_pool)
        unknown_support = sorted(support_set - set(table.row_ids))
        if unknown_support:
            raise ValueError("allowed support pool contains rows absent from table")
        if len(support_pool) != len(support_set):
            raise ValueError("allowed support pool contains duplicate rows")
    candidates = [row_id for row_id in support_pool if row_id != query_row_id]
    if not candidates:
        raise ValueError("no support candidates remain after excluding the query")
    requested_support_size = (
        config.effective_support_sizes[episode_index % len(config.effective_support_sizes)]
        if support_size is None else support_size
    )
    if requested_support_size < 1:
        raise ValueError("episode support_size must be positive")
    if requested_support_size > len(candidates):
        raise ValueError(
            f"requested support_size={requested_support_size} exceeds the "
            f"{len(candidates)} rows available after reserving the query"
        )
    support_count = requested_support_size
    if table.task_type == TaskType.CLASSIFICATION and config.balance_classification_support:
        support_ids = _classification_support(table, candidates, support_count, support_rng)
    else:
        indices = support_rng.choice(len(candidates), size=support_count, replace=False)
        support_ids = [candidates[int(index)] for index in indices]
    support_rng.shuffle(support_ids)

    feature_ids = list(table.features.columns)
    if config.permute_features:
        feature_rng.shuffle(feature_ids)

    if table.task_type == TaskType.CLASSIFICATION:
        choices = list(table.class_choices)
        symbols = [chr(ord("A") + index) for index in range(len(choices))]
        if len(symbols) > 26:
            raise ValueError("classification tables with more than 26 classes are unsupported")
        if config.permute_class_symbols:
            label_rng.shuffle(symbols)
        return SourceEpisode.build(
            split_manifest_id=split_manifest_id,
            table_id=table.table_id,
            source_family_id=table.source_family_id,
            task_type=table.task_type,
            support_row_ids=support_ids,
            query_row_id=query_row_id,
            feature_ids=feature_ids,
            episode_seed=seed,
            query_target=str(table.target.loc[query_row_id]),
            target_protocol_id=config.classification_protocol_id,
            class_choices=choices,
            label_to_symbol=list(zip(choices, symbols, strict=True)),
            support_targets=[str(table.target.loc[row_id]) for row_id in support_ids],
        )

    support_targets = [float(table.target.loc[row_id]) for row_id in support_ids]
    reference = regression_reference(support_targets)
    return SourceEpisode.build(
        split_manifest_id=split_manifest_id,
        table_id=table.table_id,
        source_family_id=table.source_family_id,
        task_type=table.task_type,
        support_row_ids=support_ids,
        query_row_id=query_row_id,
        feature_ids=feature_ids,
        episode_seed=seed,
        query_target=render_numeric(float(table.target.loc[query_row_id])),
        target_protocol_id=config.regression_protocol_id,
        regression_scale=reference.scale,
        regression_fallback=reference.median,
        support_targets=[render_numeric(value) for value in support_targets],
    )


def sample_evaluation_corpus(
    tables: Sequence[NormalizedTable],
    split_manifest: TableSplitManifest,
    config: EvaluationSamplingConfig,
    *,
    split: str = "evaluation",
    row_partitions: Mapping[str, tuple[Sequence[str], Sequence[str]]] | None = None,
) -> list[SourceEpisode]:
    """Freeze non-repeated, class-stratified queries for table-level evaluation.

    `row_partitions` maps a table to `(support_pool, query_pool)` when the table
    carries a predefined split, as every BeyondArena task does. Support is then
    confined to the train side and queries to the test side, which is the only
    way a temporally or group-split table can be scored honestly: drawing support
    from the whole table would take rows from after the query, or from the
    query's own group, and inflate the result while looking ordinary.

    Without a partition the table is treated as exchangeable and support is drawn
    from everything the query set does not use, which is the original behaviour.
    """

    config.validate()
    records = {record.table_id: record for record in split_manifest.records if record.split == split}
    by_id = {table.table_id: table for table in tables}
    if set(records) != set(by_id):
        raise ValueError("evaluation tables must exactly match the requested manifest split")
    # Computed once: the property re-canonicalizes every split record per access.
    split_manifest_id = split_manifest.manifest_id
    sampling = EpisodeSamplingConfig(
        total_episodes=1,
        support_size=config.support_size,
        global_seed=config.global_seed,
        balance_classification_support=True,
    )
    episodes: list[SourceEpisode] = []
    for table_id in sorted(by_id):
        table = by_id[table_id]
        record = records[table_id]
        if table.source_family_id != record.source_family_id or table.task_type != record.task_type:
            raise ValueError(f"normalized table metadata mismatch: {table_id}")
        partition = None if row_partitions is None else row_partitions.get(table_id)
        if partition is None:
            support_candidates, query_candidates = None, list(table.row_ids)
        else:
            support_candidates = [str(row_id) for row_id in partition[0]]
            query_candidates = [str(row_id) for row_id in partition[1]]
            unknown = sorted((set(support_candidates) | set(query_candidates)) - set(table.row_ids))
            if unknown:
                raise ValueError(f"partition for {table_id} names rows absent from the table")
            overlap = sorted(set(support_candidates) & set(query_candidates))
            if overlap:
                raise ValueError(
                    f"partition for {table_id} shares {len(overlap)} rows between support and query"
                )
            if len(support_candidates) < config.support_size:
                raise ValueError(
                    f"{table_id} offers {len(support_candidates)} support rows, "
                    f"below support_size={config.support_size}"
                )
        if table.task_type == TaskType.CLASSIFICATION:
            query_ids: list[str] = []
            if partition is not None and len(query_candidates) < config.min_class_rows:
                raise ValueError(
                    f"{table_id} offers {len(query_candidates)} query-pool rows, "
                    f"below min_class_rows={config.min_class_rows}"
                )
            for label in table.class_choices:
                candidates = [row_id for row_id in query_candidates if str(table.target.loc[row_id]) == label]
                ranked = sorted(candidates, key=lambda row_id: (
                    stable_seed(config.global_seed, table_id, "query", label, row_id), row_id
                ))
                # The per-class floor applies only when support shares the query
                # pool. With a partition the floor is on the pool as a whole,
                # checked above: a rare test class costs nothing structurally,
                # and both classification metrics tolerate one -- log loss is
                # defined on a single row and per-class ROC AUC is restricted to
                # the classes actually present. Temporal and grouped splits shift
                # the class mix by design, so demanding 16 rows of every class
                # would reject the benchmark's whole point.
                if partition is None and len(ranked) < config.min_class_rows:
                    raise ValueError(
                        f"class {label!r} in {table_id} has {len(ranked)} query-pool rows, "
                        f"below min_class_rows={config.min_class_rows}"
                    )
                # Without a partition, support shares the query pool, so a class
                # must keep a row back or the support set cannot represent it and
                # the answer becomes unreachable. A partitioned table draws
                # support from the train side instead, so its query pool can be
                # spent in full.
                spare = 0 if partition is not None else 1
                taken = min(config.queries_per_class, len(ranked) - spare)
                query_ids.extend(ranked[:taken])
        else:
            ranked = sorted(query_candidates, key=lambda row_id: (
                stable_seed(config.global_seed, table_id, "query", row_id), row_id
            ))
            # Adapt down to what the pool holds, exactly as the classification
            # branch does. A fixed 128 is a budget, not a correctness rule, and
            # enforcing it threw away most of BeyondArena's temporal tasks --
            # an eighteen-way temporal split of a 1,197-row table leaves test
            # sides of about twenty rows, which are scoreable, just noisier.
            available = len(ranked) - (0 if partition is not None else config.support_size)
            if available < config.min_class_rows:
                raise ValueError(
                    f"{table_id} offers {max(available, 0)} regression query rows, "
                    f"below min_class_rows={config.min_class_rows}"
                )
            query_ids = ranked[:min(config.regression_queries_per_table, available)]
        query_set = set(query_ids)
        if support_candidates is None:
            support_pool = [row_id for row_id in table.row_ids if row_id not in query_set]
        else:
            support_pool = list(support_candidates)
        if len(support_pool) < config.support_size:
            raise ValueError(f"insufficient disjoint support rows in {table_id}")
        if config.shared_support_sets:
            # The query rows are outside the train side, so the draw of a set
            # does not depend on its query. Without a partition the draw
            # excludes each query row, and the set would differ per query.
            if partition is None:
                raise ValueError(f"shared support sets need a train/test partition: {table_id}")
            for set_index in range(config.shared_support_sets):
                for row_id in query_ids:
                    episodes.append(sample_table_episode(
                        table,
                        split_manifest_id=split_manifest_id,
                        config=sampling,
                        episode_index=set_index,
                        query_row_id=row_id,
                        allowed_support_row_ids=support_pool,
                    ))
            continue
        for index, row_id in enumerate(query_ids):
            episodes.append(sample_table_episode(
                table,
                split_manifest_id=split_manifest_id,
                config=sampling,
                episode_index=index,
                query_row_id=row_id,
                allowed_support_row_ids=support_pool,
            ))
    return episodes


def sample_source_corpus(
    tables: Sequence[NormalizedTable],
    split_manifest: TableSplitManifest,
    config: EpisodeSamplingConfig,
    *,
    split: str = "train",
) -> list[SourceEpisode]:
    config.validate()
    if len({table.table_id for table in tables}) != len(tables):
        raise ValueError("normalized table collection contains duplicate IDs")
    by_id = {table.table_id: table for table in tables}
    eligible_records = [record for record in split_manifest.records if record.split == split]
    missing = [record.table_id for record in eligible_records if record.table_id not in by_id]
    if missing:
        raise ValueError(f"normalized tables missing manifest entries: {', '.join(sorted(missing))}")

    eligible: list[NormalizedTable] = []
    for record in eligible_records:
        table = by_id[record.table_id]
        if table.source_family_id != record.source_family_id or table.task_type != record.task_type:
            raise ValueError(f"normalized table metadata mismatch: {table.table_id}")
        eligible.append(table)
    if not eligible:
        raise ValueError(f"no eligible tables for split {split!r}")

    by_task: dict[TaskType, list[NormalizedTable]] = {}
    for table in eligible:
        by_task.setdefault(table.task_type, []).append(table)
    task_types = sorted(by_task, key=lambda task: task.value)
    episodes: list[SourceEpisode] = []
    # Cycle independently within each task type. This gives every task the same
    # curriculum and exact (up to one episode) size balance even in scale runs
    # where most tables are sampled only once.
    # manifest_id canonicalizes every split record on each access; computed once
    # here rather than per episode, where it made sampling quadratic in the
    # corpus size (the 64k-table delta spent ten hours in this loop).
    split_manifest_id = split_manifest.manifest_id
    task_support_ordinals: dict[TaskType, int] = {}
    support_sizes = config.effective_support_sizes
    if config.sample_tables_without_replacement:
        if config.total_episodes > len(eligible):
            raise ValueError(
                "cannot sample tables without replacement: total_episodes "
                f"({config.total_episodes}) exceeds eligible tables ({len(eligible)})"
            )
        ordered = sorted(eligible, key=lambda table: table.table_id)
        table_rng = np.random.RandomState(
            stable_seed(config.global_seed, "table-order", split, split_manifest_id)
        )
        episode_tables = [ordered[index] for index in table_rng.permutation(len(ordered))]
        episode_tables = episode_tables[:config.total_episodes]
    else:
        episode_tables = []
        for episode_index in range(config.total_episodes):
            task_type = task_types[episode_index % len(task_types)]
            task_tables = sorted(by_task[task_type], key=lambda table: table.table_id)
            table_rng = np.random.RandomState(
                stable_seed(config.global_seed, "table", episode_index)
            )
            episode_tables.append(task_tables[int(table_rng.randint(len(task_tables)))])

    for episode_index, table in enumerate(episode_tables):
        task_type = table.task_type
        ordinal = task_support_ordinals.get(task_type, 0)
        offset = stable_seed(config.global_seed, "support-size", task_type.value) % len(support_sizes)
        support_size = support_sizes[(offset + ordinal) % len(support_sizes)]
        if support_size >= len(table.row_ids):
            feasible = [size for size in support_sizes if size < len(table.row_ids)]
            if not feasible:
                raise ValueError(
                    f"{table.table_id} has no feasible declared support size; "
                    f"rows={len(table.row_ids)}, support_sizes={support_sizes}"
                )
            # Never invent a support size by truncating. A short table receives
            # the largest declared k it can support after reserving one query.
            support_size = max(feasible)
        task_support_ordinals[task_type] = ordinal + 1
        episodes.append(sample_table_episode(
            table,
            split_manifest_id=split_manifest_id,
            config=config,
            episode_index=episode_index,
            support_size=support_size,
        ))
    return episodes
