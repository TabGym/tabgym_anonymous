"""Test-suite contamination control for post-training corpora.

The research plan requires that every table underlying an evaluation suite is kept
out of the post-training and validation corpora *by source family*, not merely by
table name. Two suites are treated as test material:

``tabarena``
    A registered TabGym benchmark. Its members resolve directly to
    ``TabularDatasetID`` names, so exclusion is exact.

``llmtabbench``
    No longer a benchmark we run or report. The list stays for the same reason
    ``tabarena``'s does: it is a content-level handle on registered tables that
    BeyondArena also evaluates. Fifteen tables are blocked by this entry alone,
    and at least one of them -- ``REG_PROFESSIONAL_STUDENT_PERFORMANCE_PORTUGAL``,
    which BeyondArena carries as ``student_portuguese_performance`` -- is a live
    reported task. Deleting the entry would make it trainable, and nothing
    downstream would report the contamination.

    Its 32 real datasets came from a pinned upstream checkout (commit
    ``5d9235acf2ff51e468fae316f5a2f57a5e792c3e``) and have no TabGym identifiers,
    so the correspondence to registered tables was resolved by hand and recorded
    below.

Every LLMTabBench dataset below carries the source recorded in the upstream
``REAL_DATASETS_INFO.md`` table. Registered tables are matched either by exact OpenML
dataset ID or, where TabGym ingested a re-upload of the same underlying source, by
source identity. Judgement calls in both directions are recorded explicitly so a
reviewer can audit them without re-deriving the mapping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable

LLMTABBENCH_COMMIT = "5d9235acf2ff51e468fae316f5a2f57a5e792c3e"


@dataclass(frozen=True)
class UpstreamDataset:
    """One LLMTabBench real dataset and the registered tables it rules out."""

    name: str
    source: str
    openml_id: int | None = None
    excludes: tuple[str, ...] = ()
    note: str = ""


#: The 32 real LLMTabBench datasets, in the upstream grouping order.
LLMTABBENCH_REAL_DATASETS: tuple[UpstreamDataset, ...] = (
    # --- classic datasets sourced from OpenML: exact or re-upload matches ---
    UpstreamDataset(
        "telco", "openml", 42178,
        ("BIN_CONSUMER_BLASTCHAR_TELCOM_CHURN",),
        "IBM Telco customer churn. Confirmed against OpenML metadata: 42178 is "
        "'telco-customer-churn' (7043 x 20) and TabGym's 46280 is 'blastchar' "
        "(7043 x 20), the same table. BIN_CONSUMER_CHURN_TELEPHONY (46915) is a "
        "different dataset despite the similar name: it is 'churn' (5000 x 20), the "
        "classic telecom churn benchmark, so it is not excluded here. It is held out "
        "through TabArena membership anyway.",
    ),
    UpstreamDataset(
        "pc4", "openml", 1049,
        ("BIN_COMPUTERS_PC4_CODE_DEFECTIONS",),
        "Exact OpenML ID match.",
    ),
    UpstreamDataset(
        "kc1", "openml", 1067,
        ("BIN_COMPUTERS_JM1_CODE_DEFECTIONS",),
        "NASA MDP software-defect family. KC1 itself is unregistered, but JM1 is a "
        "sibling table from the same MDP release and is excluded with it.",
    ),
    UpstreamDataset(
        "tae", "openml", 955,
        ("MUL_PROFESSIONAL_TEACHER_ASSISTANT_EVALUATION_TAE",),
        "Teaching Assistant Evaluation; TabGym holds the original upload (48).",
    ),
    UpstreamDataset(
        "irish", "openml", 451,
        ("BIN_SOCIAL_EDUCATIONAL_TRANSITIONS_IRISH",),
        "Exact OpenML ID match.",
    ),
    UpstreamDataset(
        "compas", "openml", 42193,
        ("BIN_SOCIAL_COMPASS_TWO_YEARS_OFFEND",),
        "COMPAS two-year recidivism; TabGym holds re-upload 45039.",
    ),
    UpstreamDataset(
        "vote", "openml", 56,
        ("BIN_SOCIAL_POLITICS_US_CONGRESS_VOTES",),
        "Exact OpenML ID match.",
    ),
    UpstreamDataset(
        "cancer", "openml", 15,
        ("BIN_HEALTHCARE_BREAST_CANCER_WISCONSIN",),
        "Exact OpenML ID match (Wisconsin breast cancer).",
    ),
    UpstreamDataset(
        "steel", "openml", 1504,
        ("MUL_INDUSTRIAL_STEEL_PLATES_FAULT",),
        "Steel Plates Faults; TabGym holds re-upload 40982. Upstream spells the key "
        "'steed' in its source table.",
    ),
    UpstreamDataset(
        "credit", "openml", 31,
        ("BIN_FINANCIAL_CREDIT_GERMAN",),
        "German credit (credit-g); TabGym holds re-upload 46918.",
    ),
    UpstreamDataset(
        "transfusion", "openml", 1464,
        ("BIN_HEALTHCARE_BLOOD_TRANSFUSION",),
        "Blood transfusion service centre; TabGym holds re-upload 46913.",
    ),
    UpstreamDataset(
        "fitness", "openml", 46927,
        ("BIN_SPORTS_FITNESS_CLUB_GYM_ATTENDANCE",),
        "Exact OpenML ID match.",
    ),
    UpstreamDataset(
        "diabetes", "openml", 37,
        ("BIN_HEALTHCARE_DIABETES_RISK_FACTORS",),
        "Pima Indians diabetes; TabGym holds re-upload 46921.",
    ),
    UpstreamDataset(
        "biodegr", "openml", 1494,
        ("BIN_SCIENCE_QSAR_BIODEG",),
        "QSAR biodegradation; TabGym holds re-upload 46952.",
    ),
    UpstreamDataset(
        "marketing", "openml", 46940,
        ("BIN_CONSUMER_MARKETING_CAMPAIGN",),
        "Exact OpenML ID match.",
    ),
    # --- classic datasets sourced from Kaggle / UCI / MoleculeNet ---
    UpstreamDataset(
        "adult", "kaggle:uciml/adult-census-income", None,
        ("BIN_FINANCIAL_ADULT_INCOME",),
        "UCI Adult census income; TabGym holds OpenML 1590 of the same source.",
    ),
    UpstreamDataset(
        "seismic_bumps", "kaggle:pranabroy94/seismic-bumps-data-set", None,
        ("BIN_NATURE_SEISMIC_BUMPS",),
        "UCI seismic-bumps; TabGym holds re-upload 46956.",
    ),
    UpstreamDataset(
        "san_francisco_crimes", "kaggle:kaggle/san-francisco-crime-classification", None,
        ("BIN_SOCIAL_POLICE_INCIDENTS_SAN_FRANCISCO",),
        "San Francisco police incident reports; TabGym holds OpenML 42732 of the "
        "same municipal source.",
    ),
    UpstreamDataset(
        "tech_mental_health_survey", "kaggle:osmi/mental-health-in-tech-survey", None,
        ("BIN_HEALTHCARE_MENTAL_HEALTH_TECH",),
        "OSMI mental health in tech survey; TabGym holds re-upload 46719.",
    ),
    UpstreamDataset(
        "audit", "kaggle:sid321axn/audit-data", None,
        ("BIN_FINANCIAL_AUDIT_RISK",),
        "UCI audit data; TabGym holds OpenML 42931 of the same source.",
    ),
    UpstreamDataset(
        "student_famsup", "uci:320/student+performance", None,
        ("REG_PROFESSIONAL_STUDENT_PERFORMANCE_PORTUGAL",),
        "UCI student performance (Portuguese schools); TabGym holds OpenML 44967 of "
        "the same source with a numeric target.",
    ),
    UpstreamDataset(
        "fraud", "kaggle:neharoychoudhury/credit-card-fraud-data", None,
        ("BIN_FINANCIAL_CC_FRAUD", "BIN_FINANCIAL_CC_FRAUD_TRANSACTION"),
        "Credit-card fraud detection. The upstream Kaggle table is a redistribution "
        "of the ULB credit-card fraud data; both registered credit-card fraud tables "
        "are excluded conservatively.",
    ),
    UpstreamDataset(
        "bbbp", "moleculenet:BBBP.csv", None, (),
        "Blood-brain barrier penetration. No registered TabGym equivalent; the "
        "molecular tables in the registry (MUSK, GLIOMA) are unrelated sources.",
    ),
    UpstreamDataset(
        "hiring", "kaggle:avikumart/hrdatasetclassif", None, (),
        "HR dataset (HRDataset_v14 lineage). Distinct from the registry's "
        "BIN_PROFESSIONAL_HR_ANALYTICS_JOB_CHANGE_DATA_SCIENTISTS, which is the "
        "arashnic 'Job Change of Data Scientists' Kaggle set. Same domain, different "
        "source, so the registered table stays available for training.",
    ),
    # --- the eight post-2025 additions ---
    UpstreamDataset(
        "stars", "kaggle:competitions/stars-classification", None,
        ("MUL_NATURE_SPACE_STELLAR_SDSS17",),
        "Stellar classification from SDSS photometry. The upstream link is a Kaggle "
        "competition rather than the SDSS17 dataset card, so the correspondence is "
        "not certain. Excluded conservatively because both derive from the same SDSS "
        "release; the cost is one multiclass training table.",
    ),
    UpstreamDataset(
        "machine", "kaggle:mujtabamatin/dataset-for-machine-failure-detection", None, (),
        "Machine failure detection. No registered equivalent; the registry's CPU "
        "tables (CPU_ACTIVITY, CPU_TOKYO1) are unrelated benchmarks.",
    ),
    UpstreamDataset(
        "callcenter", "mendeley:8854gk66td/2", None, (),
        "No registered equivalent.",
    ),
    UpstreamDataset(
        "bank_credit_scoring", "kaggle:kapturovalexander/bank-credit-risk-assessment", None, (),
        "No registered equivalent. The registry's bankruptcy and bank-marketing "
        "tables are different sources.",
    ),
    UpstreamDataset(
        "extrovert", "kaggle:snigdha247/the-social-behavior-survey", None, (),
        "No registered equivalent.",
    ),
    UpstreamDataset(
        "reading", "mendeley:24wf5n2gk5/1", None, (),
        "Reading habits survey. Distinct from REG_SOCIAL_BOOK_READABILITY_CLEAR, "
        "which is the CLEAR text-readability corpus.",
    ),
    UpstreamDataset(
        "postpartum", "mendeley:4nznnrk8cg/2", None, (),
        "Postpartum depression survey. Distinct from the registry's "
        "MUL_HEALTHCARE_MATERNAL_HEALTH_RISK (UCI maternal health risk).",
    ),
    UpstreamDataset(
        "crimes_arrest", "kaggle:anacpricciardi/chicage-crimes-2025", None, (),
        "Chicago crimes 2025. Distinct from REG_SOCIAL_US_CRIME (UCI communities "
        "and crime).",
    ),
)


def llmtabbench_excluded_table_ids() -> tuple[str, ...]:
    """Registered tables ruled out because LLMTabBench evaluates their source."""

    excluded: set[str] = set()
    for dataset in LLMTABBENCH_REAL_DATASETS:
        excluded.update(dataset.excludes)
    return tuple(sorted(excluded))


def llmtabbench_exclusion_reasons() -> dict[str, str]:
    """Map each excluded registered table to the upstream dataset that rules it out."""

    reasons: dict[str, str] = {}
    for dataset in LLMTABBENCH_REAL_DATASETS:
        for table_id in dataset.excludes:
            reasons[table_id] = dataset.name
    return reasons


def _registry_held_out() -> dict:
    """The held-out tables whose ids come from the dataset registry.

    `reference/registry_held_out.json` holds them, so this module needs no
    registry. `python -m tabgym.data.registry_catalog write-held-out` writes the
    file from the registry, and `test/test_registry_held_out.py` compares the two.
    """

    path = Path(__file__).resolve().parent / "reference" / "registry_held_out.json"
    return json.loads(path.read_text())


def tabarena_excluded_table_ids() -> tuple[str, ...]:
    """Registered tables barred from training because BeyondArena contains them.

    TabArena is no longer an evaluation suite we report -- 49 of its 51 datasets
    are inside BeyondArena, so reporting both would present one body of evidence
    twice. It stays here in a different role: this list is our only content-level
    handle on which *registered* tables BeyondArena covers.

    That handle is partial. BeyondArena's dataset names do not match our registry
    by any normalization (`jm1` against `BIN_COMPUTERS_JM1_CODE_DEFECTIONS`
    resolves 1 of 142 by name), so the remaining ~93 BeyondArena datasets are not
    yet blocked. Closing that gap needs a content-level match -- column names and
    shapes, the way the subset check was verified -- not a wider name match,
    which produced false pairs like `diabetes` against `diabetes_130_us`.
    """

    return tuple(sorted(_registry_held_out()["tabarena"]))


#: STRABLE folders whose source table is registered here, confirmed by column
#: overlap (fraction of the smaller table's columns matched, in the comment).
#: Name similarity alone produced false pairs before; a folder enters this map
#: only after its columns were compared. Both sides were downloaded and at
#: least half of the smaller table's columns had to match by lowercased name.
#:
#: Rejected candidates, same method, kept out because the overlap fell short of
#: half the smaller table's columns:
#:   yelp_business vs MUL_FOOD_YELP_REVIEWS                            0/6  = 0.00
#:   michelin-ratings vs MUL_FOOD_MICHELIN_GUIDE_RESTAURANTS            4/11 = 0.36
#:   kickstarter-projects vs BIN_PROFESSIONAL_KICKSTARTER_FUNDING       4/9  = 0.44
#:   museums vs REG_SOCIAL_MUSEUMS_US_REVENUES                         2/21 = 0.10
#:   california-houses vs REG_HOUSES_CALIFORNIA_HOUSES                 0/8  = 0.00
#: Each pair shares a domain and a plausible name but is a different underlying
#: table. The STRABLE side and the registry side were pulled from unrelated
#: sources despite the name match.
#:
#: Column overlap decided each candidate, but the candidates themselves came
#: from name similarity, so a registered table STRABLE also carries under an
#: unrelated name would never have been proposed. Coverage of that case rests
#: on the fingerprint audit, which compares content rather than names.
STRABLE_REGISTRY_MATCHES: dict[str, tuple[str, ...]] = {
    "mercari": ("REG_CONSUMER_MERCARI_ONLINE_MARKETPLACE",),  # 6/8 columns = 0.75
    "chocolate-bar-ratings": ("REG_FOOD_CHOCOLATE_BAR_RATINGS",),  # 4/8 columns = 0.50
    "clear-corpus": ("REG_SOCIAL_BOOK_READABILITY_CLEAR",),  # 28/30 columns = 0.93
    "beer-ratings": ("REG_FOOD_BEER_RATINGS",),  # 20/21 columns = 0.95
    "osha-accidents": ("BIN_TRANSPORTATION_OSHA_ACCIDENT_INJURY_DATA",),  # 16/16 columns = 1.00
    "wine-dataset": ("MUL_FOOD_WINE_REVIEW",),  # 3/5 columns = 0.60
    "sf-building-permits": ("REG_HOUSES_SAN_FRANCISCO_PERMITS_APPLICATIONS",),  # 27/34 columns = 0.79
    "ramen-ratings": ("REG_FOOD_RAMEN_RATINGS_2022",),  # 4/4 columns = 1.00
}


def strable_excluded_table_ids() -> tuple[str, ...]:
    """Registered tables barred from training because STRABLE evaluates them."""

    return tuple(sorted({t for tables in STRABLE_REGISTRY_MATCHES.values() for t in tables}))


def strable_exclusion_reasons() -> dict[str, str]:
    return {t: folder for folder, tables in STRABLE_REGISTRY_MATCHES.items() for t in tables}


def multabench_excluded_table_ids() -> tuple[str, ...]:
    """Registered tables barred because MulTaBench's text half was curated from them.

    Each MulTaBench dataset's metadata names the registry table it came from,
    so this list is exact rather than name-matched. Every text dataset counts,
    including the two the class cap keeps out of our corpus: held out is not the
    same as reported.
    """

    return tuple(sorted(set(multabench_exclusion_reasons())))


def multabench_exclusion_reasons() -> dict[str, str]:
    """Map each registered table MulTaBench's text half was curated from to its slug.

    ``metadata.json.dataset_id`` carries a ``_TEXT_`` infix after the type
    prefix (``BIN_TEXT_...``, ``MUL_TEXT_...``, ``REG_TEXT_...``). That is
    MulTaBench's own marker distinguishing its text-tabular half from the
    separate image-tabular half it also curates, a token our registry does not
    use.
    Stripping the infix resolves all 20 to a registered table whose domain
    matches the slug (fake job posting, jigsaw toxicity, kickstarter funding,
    and so on), so this is a naming difference between the two projects, not a
    coincidental match. A ``dataset_id`` that still does not resolve after
    stripping is reported and left out rather than guessed at.
    """

    return dict(_registry_held_out()["multabench"])


def multabench_image_excluded_table_ids() -> tuple[str, ...]:
    """Registered tables barred because MulTaBench's image half was curated from them."""

    return tuple(sorted(set(multabench_image_exclusion_reasons())))


def multabench_image_exclusion_reasons() -> dict[str, str]:
    """Map each registered table behind MulTaBench's image half to its slug.

    The image datasets carry an ``_IMAGE_`` infix after the type prefix. The
    registry does not use it, so the function removes it. Four metadata
    ``dataset_id`` values differ from the upstream enum names, so the function
    tries both forms. It keeps each name that the registry resolves. Today
    none resolves, because the registry holds no image tables.
    """

    return dict(_registry_held_out()["multabench-image"])


#: Suites whose member tables may never enter a training or validation corpus.
#: STRABLE and MulTaBench are reported; TabArena and LLMTabBench are not, and
#: stand in for BeyondArena, which is the suite their exclusions actually
#: protect. See `tabarena_excluded_table_ids` for what that coverage does and
#: does not reach.
TEST_SUITES: tuple[str, ...] = ("tabarena", "llmtabbench", "strable", "multabench", "multabench-image")


def held_out_table_ids(suites: Iterable[str] = TEST_SUITES) -> tuple[str, ...]:
    """Return every registered table barred from training by the named test suites."""

    resolvers = {
        "tabarena": tabarena_excluded_table_ids,
        "llmtabbench": llmtabbench_excluded_table_ids,
        "strable": strable_excluded_table_ids,
        "multabench": multabench_excluded_table_ids,
        "multabench-image": multabench_image_excluded_table_ids,
    }
    requested = tuple(suites)
    unknown = sorted(set(requested) - set(resolvers))
    if unknown:
        raise ValueError(f"unknown test suites: {', '.join(unknown)}")
    held: set[str] = set()
    for suite in requested:
        held.update(resolvers[suite]())
    return tuple(sorted(held))


#: Dataset metadata as published in the LLMTabBench paper's tables: rows,
#: features, and number of target classes. Sizes marked 1000* upstream are
#: subsampled, so a row-count difference there is expected and not evidence
#: against identity; a *class-count* difference is, because it means the
#: prediction task differs.
#:
#: Three of the paper's datasets binarize a multiclass original -- tae from 3
#: classes, steel from 7, san_francisco_crimes from ~39. The registered tables
#: hold the multiclass originals, so scoring them measures a different task than
#: the benchmark does. That is invisible if identity is judged by data source
#: alone, which is how those three were first graded as suite members.
PAPER_METADATA: dict[str, tuple[int, int, int, bool]] = {
    # name: (rows, features, target classes, upstream subsamples to 1000)
    "diabetes": (768, 8, 2, False),
    "transfusion": (748, 4, 2, False),
    "cancer": (699, 9, 2, False),
    "marketing": (2240, 25, 2, False),
    "telco": (1000, 19, 2, True),
    "adult": (1000, 13, 2, True),
    "fitness": (1500, 6, 2, False),
    "tech_mental_health_survey": (51, 22, 2, False),
    "credit": (1000, 20, 2, False),
    "audit": (776, 26, 2, False),
    "fraud": (1000, 14, 2, True),
    "tae": (151, 5, 2, False),
    "irish": (500, 5, 2, False),
    "student_famsup": (1298, 32, 2, False),
    "pc4": (1458, 37, 2, False),
    "kc1": (2109, 21, 2, False),
    "steel": (1941, 33, 2, False),
    "compas": (1000, 13, 2, True),
    "vote": (435, 16, 2, False),
    "san_francisco_crimes": (1000, 8, 2, True),
    "biodegr": (1055, 41, 2, False),
    "seismic_bumps": (2584, 18, 2, False),
    "hiring": (1000, 17, 2, True),
    "bbbp": (2039, 18, 2, False),
}


#: LLMTabBench publishes two suites, and they answer different questions.
#:
#: The main suite is 24 datasets. The post-cutoff suite is 8 more, one per
#: knowledge domain, all published after October 2024 with hand-constructed
#: binary targets -- built so that a model trained before the cutoff cannot have
#: memorized them. That makes the second suite the contamination control, and
#: worth reporting separately rather than pooled: a result that holds only on the
#: main suite is consistent with memorization, while one that holds on the
#: post-cutoff suite is not.
POST_CUTOFF_SUITE: frozenset[str] = frozenset({
    "bank_credit_scoring", "callcenter", "postpartum", "machine",
    "stars", "crimes_arrest", "reading", "extrovert",
})


def upstream_suite_of(name: str) -> str:
    """Which published LLMTabBench suite an upstream dataset belongs to."""

    return "post_cutoff" if name in POST_CUTOFF_SUITE else "main"


#: How firmly each upstream dataset corresponds to a registered table.
#:
#: `excludes` above is a *contamination blocklist*: deliberately over-inclusive,
#: because the cost of wrongly excluding a training table is one table while the
#: cost of wrongly including one is a leaked benchmark. That is the right bias
#: for deciding what not to train on, and the wrong one for deciding what the
#: benchmark *is* -- reusing it as suite membership puts tables in the suite that
#: are not the upstream datasets at all.
#:
#: The upstream `fraud` table is the clearest case: it carries 615 positives and
#: draws 32 for a support set, while BIN_FINANCIAL_CC_FRAUD_TRANSACTION has 16
#: positives in total. They are not the same data, and the note says as much.
#:
#:   exact       same OpenML ID
#:   reupload    a re-upload of the same dataset, same prediction task
#:   same_source same underlying data, target correspondence not verified
#:   other_task  same source, but upstream predicts something else
#:   unverified  correspondence not established; blocked only as a precaution
#:
#: Only `exact` and `reupload` are treated as suite members: those are the cases
#: where scoring our table reproduces the upstream benchmark's task.
SUITE_IDENTITY: dict[str, tuple[str | None, str]] = {
    "telco": ("BIN_CONSUMER_BLASTCHAR_TELCOM_CHURN", "exact"),
    "pc4": ("BIN_COMPUTERS_PC4_CODE_DEFECTIONS", "exact"),
    "irish": ("BIN_SOCIAL_EDUCATIONAL_TRANSITIONS_IRISH", "exact"),
    "vote": ("BIN_SOCIAL_POLITICS_US_CONGRESS_VOTES", "exact"),
    "cancer": ("BIN_HEALTHCARE_BREAST_CANCER_WISCONSIN", "exact"),
    "fitness": ("BIN_SPORTS_FITNESS_CLUB_GYM_ATTENDANCE", "exact"),
    "marketing": ("BIN_CONSUMER_MARKETING_CAMPAIGN", "exact"),
    # Paper binarizes the 3-class original; the registered table is multiclass.
    "tae": ("MUL_PROFESSIONAL_TEACHER_ASSISTANT_EVALUATION_TAE", "other_task"),
    # Same target (two_year_recid); the paper subsamples to 1000.
    "compas": ("BIN_SOCIAL_COMPASS_TWO_YEARS_OFFEND", "reupload"),
    # Paper binarizes the 7-class original; the registered table is multiclass.
    "steel": ("MUL_INDUSTRIAL_STEEL_PLATES_FAULT", "other_task"),
    "credit": ("BIN_FINANCIAL_CREDIT_GERMAN", "reupload"),
    "transfusion": ("BIN_HEALTHCARE_BLOOD_TRANSFUSION", "reupload"),
    "diabetes": ("BIN_HEALTHCARE_DIABETES_RISK_FACTORS", "reupload"),
    "biodegr": ("BIN_SCIENCE_QSAR_BIODEG", "reupload"),
    "seismic_bumps": ("BIN_NATURE_SEISMIC_BUMPS", "reupload"),
    # Paper uses a 51-row, 22-feature subsample; ours is 1259 rows and 26
    # features, so the correspondence is not established.
    "tech_mental_health_survey": ("BIN_HEALTHCARE_MENTAL_HEALTH_TECH", "same_source"),
    # Same underlying source, but the note does not establish that the prediction
    # target matches upstream's. Scoring these may measure a different task.
    # Same source and same target (income > 50K); the paper subsamples to 1000.
    "adult": ("BIN_FINANCIAL_ADULT_INCOME", "reupload"),
    # Ours has exactly twice the rows and ten more features: likely the two
    # upstream CSVs concatenated rather than the single audit table.
    "audit": ("BIN_FINANCIAL_AUDIT_RISK", "same_source"),
    # Paper binarizes ~39 incident-resolution classes into arrest/no-arrest.
    # Ours is already binary but the cut point is not verified as the same.
    "san_francisco_crimes": ("BIN_SOCIAL_POLICE_INCIDENTS_SAN_FRANCISCO", "same_source"),
    # JM1 and KC1 are distinct tables within the NASA MDP family.
    "kc1": ("BIN_COMPUTERS_JM1_CODE_DEFECTIONS", "other_task"),
    # Upstream predicts family support; the registered table is a regression on
    # the same rows. Same data, different question.
    "student_famsup": ("REG_PROFESSIONAL_STUDENT_PERFORMANCE_PORTUGAL", "other_task"),
    "fraud": (None, "unverified"),
    # Table XIV describes stars as a Kaggle competition with Hipparcos-style
    # photometric and parallax features (giant vs dwarf), not SDSS17 photometry.
    # The registered MUL_NATURE_SPACE_STELLAR_SDSS17 is a different dataset; it
    # stays on the contamination blocklist as a precaution only.
    "stars": (None, "no_registry_equivalent"),
    # No registered equivalent at all. These nine are reachable only through the
    # upstream export path, and are the sole genuine coverage loss if that source
    # is dropped: 9 of LLMTabBench's 32 datasets.
    "bbbp": (None, "no_registry_equivalent"),
    "hiring": (None, "no_registry_equivalent"),
    "machine": (None, "no_registry_equivalent"),
    "callcenter": (None, "no_registry_equivalent"),
    "bank_credit_scoring": (None, "no_registry_equivalent"),
    "extrovert": (None, "no_registry_equivalent"),
    "reading": (None, "no_registry_equivalent"),
    "postpartum": (None, "no_registry_equivalent"),
    "crimes_arrest": (None, "no_registry_equivalent"),
}

#: Identity grades that make a registered table a member of the upstream suite.
SUITE_MEMBER_GRADES: frozenset[str] = frozenset({"exact", "reupload"})


def llmtabbench_suite_table_ids() -> tuple[str, ...]:
    """Registered tables that genuinely are LLMTabBench datasets.

    Distinct from llmtabbench_excluded_table_ids, which is the conservative
    contamination blocklist and must stay over-inclusive.
    """

    return tuple(sorted(
        table for table, grade in SUITE_IDENTITY.values()
        if table is not None and grade in SUITE_MEMBER_GRADES
    ))


def llmtabbench_identity_review() -> dict[str, tuple[str | None, str]]:
    """Upstream datasets whose registered correspondence is not suite-grade."""

    return {
        name: value for name, value in sorted(SUITE_IDENTITY.items())
        if value[1] not in SUITE_MEMBER_GRADES
    }


def benchmark_memberships() -> dict[str, tuple[str, ...]]:
    """Map each registered table to every evaluation suite that contains it.

    Membership is a property of a table, not a partition of tables. Eight tables
    belong to both TabArena and LLMTabBench, and evaluating them once per suite
    scored the same data twice on different episodes -- doubles that cannot be
    compared and should not be averaged. Assigning each shared table to just one
    suite would instead shrink the other, understating a benchmark by omitting
    datasets it genuinely contains.

    So a table is evaluated once, and reported under every suite that claims it.

    Membership is verified identity, never the decontamination blocklist: the two
    answer different questions, and conflating them inflates a suite with tables
    it does not contain. The "tabarena" entry is retained as a contamination and
    mapping handle -- TabArena is no longer reported as a headline suite, since
    BeyondArena contains 49 of its 51 datasets.
    """

    memberships: dict[str, set[str]] = {}
    for table_id in tabarena_excluded_table_ids():
        memberships.setdefault(table_id, set()).add("tabarena")
    # The verified suite, not the blocklist. The blocklist is deliberately
    # over-inclusive -- it carries precautionary fraud exclusions, a JM1/kc1
    # near-miss, and original multiclass tasks whose LLMTabBench cell is a
    # different binary problem. Those must never train, but calling them suite
    # members would credit LLMTabBench with 24 tables when 14 are verified, and
    # would report results on tables the benchmark does not contain.
    for table_id in llmtabbench_suite_table_ids():
        memberships.setdefault(table_id, set()).add("llmtabbench")
    return {table: tuple(sorted(suites)) for table, suites in sorted(memberships.items())}


def shared_evaluation_tables() -> tuple[str, ...]:
    """Tables claimed by more than one evaluation suite."""

    return tuple(
        table for table, suites in benchmark_memberships().items() if len(suites) > 1
    )


def held_out_reasons(suites: Iterable[str] = TEST_SUITES) -> dict[str, str]:
    """Map each held-out table to a human-auditable reason string."""

    requested = tuple(suites)
    reasons: dict[str, str] = {}
    if "tabarena" in requested:
        for table_id in tabarena_excluded_table_ids():
            reasons[table_id] = "test_suite:tabarena"
    if "llmtabbench" in requested:
        for table_id, upstream in llmtabbench_exclusion_reasons().items():
            existing = reasons.get(table_id)
            tag = f"test_suite:llmtabbench:{upstream}"
            reasons[table_id] = f"{existing}+{tag}" if existing else tag
    if "strable" in requested:
        for table_id, folder in strable_exclusion_reasons().items():
            existing = reasons.get(table_id)
            tag = f"test_suite:strable:{folder}"
            reasons[table_id] = f"{existing}+{tag}" if existing else tag
    if "multabench" in requested:
        for table_id, slug in multabench_exclusion_reasons().items():
            existing = reasons.get(table_id)
            tag = f"test_suite:multabench:{slug}"
            reasons[table_id] = f"{existing}+{tag}" if existing else tag
    return reasons
