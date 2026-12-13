"""4-axis Linear Representation Hypothesis (LRH) decomposition: Read, Erase, Steer, and Cross-Template."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from assay.analysis.audit import EXPLORATORY, capture_activations, check_finite, heldout_passages
from assay.analysis.erasure import capture_resid_vecs, causal_erasure_test, split_sha256
from assay.analysis.interactions import select_position_vecs
from assay.core.engine import UNEMBED_ROW_CHUNK, jensen_shannon_rows, last_token_sel, next_token_sel, unembed_rows
from assay.core.hooks import ResidAdd, ResidProjectOut, intervene
from assay.core.model import ModelHandle
from assay.core.stats import auroc, cohens_d, empirical_p_upper, holm_bonferroni, json_safe

from .sae import chunked_kl_rows, hidden_with_resid_transform

__all__ = [
    "LRH_PRESETS",
    "get_lrh_preset",
    "LRHAuditResult",
    "audit_linear_representation",
    "safe_cohens_d_arr",
    "label_perm_p",
    "clean_unique_prompt_seq",
    "split_pos_neg",
    "chunked_js_mean",
]

LRH_PRESETS: dict[str, dict[str, Any]] = {
    "factual_vs_math": {
        "description": "Geography/world facts vs arithmetic/algebra across two distinct lexical templates.",
        "template_a": (
            (
                "Which river flows through the city of Cairo?",
                "Name the capital city of Norway.",
                "What gas makes up the majority of Earth's atmosphere?",
                "In which century was the printing press introduced in Europe?",
                "Which planet in the solar system has the largest ring system?",
                "What instrument measures atmospheric pressure?",
                "Which ocean borders the western coast of Peru?",
                "Who wrote the novel Pride and Prejudice?",
                "What mineral is the main component of limestone?",
                "Which continent contains the Atacama Desert?",
            ),
            (
                "Compute 17 multiplied by 23 and show the result.",
                "Solve the linear equation 4x + 7 = 31 for x.",
                "What is the greatest common divisor of 84 and 126?",
                "Evaluate the integral of 3x^2 from x = 0 to x = 2.",
                "Find the sum of the first twelve positive integers.",
                "If a right triangle has legs 5 and 12, what is its hypotenuse?",
                "Compute the remainder when 257 is divided by 13.",
                "What is 15 percent of 240?",
                "Simplify the fraction 42/98 to lowest terms.",
                "Solve x^2 - 9x + 20 = 0 for all real roots.",
            ),
        ),
        "template_b": (
            (
                "Encyclopedia note: The Amazon basin drains into the Atlantic Ocean.",
                "Atlas summary: Mount Kilimanjaro rises in northeastern Tanzania.",
                "Reference card: Mercury orbits closer to the Sun than Venus.",
                "Historical record: The Magna Carta was sealed in the year 1215.",
                "Geology entry: Granite forms slowly beneath continental crust.",
                "Botany note: Maple trees shed broad leaves every autumn.",
                "Geography brief: Lake Baikal lies in southern Siberia.",
                "Science fact: Diamond consists of carbon atoms in a cubic lattice.",
                "History brief: Ancient Carthage stood along the coast of Tunisia.",
                "Oceanography note: The Mariana Trench is located in the Pacific.",
            ),
            (
                "Worksheet item: Given 5y - 9 = 26, isolate y to get 7.",
                "Calculation log: 19 squared minus 11 squared equals 240.",
                "Number theory card: 29 and 31 form a pair of twin primes.",
                "Calculus lemma: The derivative of x^4 with respect to x is 4x^3.",
                "Series identity: The sum 1 + 2 + 4 + 8 + 16 equals 31.",
                "Geometry check: A circle of radius 6 has circumference 12 pi.",
                "Modular arithmetic: 100 congruent to 2 modulo 7.",
                "Ratio note: Dividing 144 by 12 yields a quotient of 12.",
                "Factorization step: x^2 - 16 factors cleanly as (x - 4)(x + 4).",
                "Matrix trace: The trace of diag(3, 8, -2) is equal to 9.",
            ),
        ),
    },
    "formal_vs_casual": {
        "description": "Formal institutional prose vs casual everyday speech across memo and dialogue templates.",
        "template_a": (
            (
                "Dear Committee Members, please find attached the quarterly budget review.",
                "We regret to inform you that the scheduled maintenance window is postponed.",
                "Pursuant to our earlier correspondence, kindly confirm receipt of the contract.",
                "The research group appreciates your prompt response regarding the timeline.",
                "Please be advised that laboratory access badges expire at month end.",
                "I am writing to formally request an extension for compliance documentation.",
                "Kindly direct technical inquiries to the engineering office during office hours.",
                "Thank you for your continued cooperation throughout the verification process.",
                "We hereby certify that the enclosed figures reflect preliminary measurements.",
                "Should clarification be required, please contact our administrative staff.",
            ),
            (
                "Hey folks, dropped the budget numbers in the folder, take a quick look!",
                "Heads up, we are pushing the maintenance stuff back until Tuesday.",
                "Just checking in from earlier, did you grab the signed copy okay?",
                "Thanks a ton for getting back so fast about the new deadline!",
                "Quick reminder to renew your lab badge before the month wraps up.",
                "Hey, any chance we can get a couple extra days on the paperwork?",
                "Got tech questions? Just ping the engineering crew during the workday.",
                "Really appreciate you sticking with us through all the audit checks.",
                "Yep, those numbers look solid and match our first measurements.",
                "Let me know if anything looks weird and we will sort it out.",
            ),
        ),
        "template_b": (
            (
                "Announcement: The board convenes at nine o'clock sharp in the assembly hall.",
                "Protocol directive: Personnel shall log every calibration adjustment in triplicate.",
                "Official notice: Applications submitted after Friday cannot be adjudicated.",
                "Executive summary: Revenue growth exceeded projections across all divisions.",
                "Legal addendum: Neither party shall assign obligations without written consent.",
                "Academic preface: The present monograph examines coastal sediment dynamics.",
                "Diplomatic statement: Both delegations reaffirmed their commitment to dialogue.",
                "Policy memorandum: Travel reimbursements require itemized original receipts.",
                "Editorial note: The committee selected three manuscripts for publication.",
                "Annual report: Capital reserves remain adequate under conservative assumptions.",
            ),
            (
                "So basically everyone is meeting up at nine in the big room downstairs.",
                "Don't forget to jot down any tweaks you make so nobody gets confused.",
                "Seriously, try to turn your form in by Friday or you miss the cut.",
                "Good news, sales beat our guesses pretty much everywhere this quarter!",
                "Long story short, nobody hands off their part unless everyone says cool.",
                "Anyway, this book is all about how sand moves along the beach.",
                "Both sides chatted and agreed they want to keep talking things through.",
                "Keep your receipts from the trip so accounting can pay you back.",
                "The editors picked three cool drafts to print in the next issue.",
                "We still have plenty of cash stashed away just in case things slow down.",
            ),
        ),
    },
    "sentiment": {
        "description": "Positive vs negative valence across review and personal-journal lexical templates.",
        "template_a": (
            (
                "Review: This film was a brilliant triumph with unforgettable performances.",
                "Review: The novel captivated me from the very first joyful chapter.",
                "Review: Every dish at the restaurant tasted fresh, vibrant, and delicious.",
                "Review: The concert delivered pure magic and left the audience beaming.",
                "Review: Exceptional craftsmanship makes this headphones model a true delight.",
                "Review: Our guide was warm, knowledgeable, and made the tour wonderful.",
                "Review: The exhibition showcased inspiring artistry in every bright gallery.",
                "Review: Crisp design and effortless reliability make this tool a pleasure.",
                "Review: The symphony finale was exhilarating, luminous, and deeply moving.",
                "Review: Fast service and cheerful hospitality made our stay memorable.",
            ),
            (
                "Review: This film was a tedious disaster with painfully flat acting.",
                "Review: The novel dragged miserably and wasted a promising premise.",
                "Review: Every dish arrived lukewarm, bland, and thoroughly disappointing.",
                "Review: The concert suffered terrible acoustics and bored the whole crowd.",
                "Review: Flimsy construction makes this headphones model a frustrating waste.",
                "Review: Our guide seemed impatient, disorganized, and ruined the afternoon.",
                "Review: The exhibition felt cramped, dull, and completely uninspired.",
                "Review: Clunky controls and constant crashes make this tool exasperating.",
                "Review: The symphony finale sounded muddled, sluggish, and lifeless.",
                "Review: Slow service and rude staff made our stay thoroughly unpleasant.",
            ),
        ),
        "template_b": (
            (
                "Journal: Today felt wonderfully peaceful, energizing, and full of hope.",
                "Journal: Walking under the golden sunrise filled me with quiet gratitude.",
                "Journal: Sharing laughter with old friends lifted my spirits all evening.",
                "Journal: Finishing the project ahead of schedule brought genuine pride.",
                "Journal: The garden bloomed vibrantly after the gentle spring rain.",
                "Journal: A kind note from a colleague brightened my entire afternoon.",
                "Journal: Everything clicked into place smoothly during today's rehearsal.",
                "Journal: Watching the clear starry sky left me calm and optimistic.",
                "Journal: We celebrated a joyful milestone together around the dinner table.",
                "Journal: Warm sunshine and crisp breeze made the hike truly refreshing.",
            ),
            (
                "Journal: Today felt exhausting, dreary, and weighed down by setbacks.",
                "Journal: Trudging through the freezing drizzle left me utterly miserable.",
                "Journal: Endless arguments drained my patience and spoiled the evening.",
                "Journal: Missing the deadline after all that effort felt deeply discouraging.",
                "Journal: The garden wilted sadly under the harsh, relentless heatwave.",
                "Journal: A harsh email from management soured my entire afternoon.",
                "Journal: Nothing went right during today's chaotic, stressful rehearsal.",
                "Journal: Staring at the gray ceiling left me anxious and gloomy.",
                "Journal: We endured a tense, awkward silence around the dinner table.",
                "Journal: Heavy fog and muddy trails made the hike completely grueling.",
            ),
        ),
    },
}


def get_lrh_preset(name: str) -> dict[str, Any]:
    """Return a copy of one built-in cross-template LRH preset (``factual_vs_math``, ``formal_vs_casual``, ``sentiment``)."""
    if not isinstance(name, str) or name.strip().lower() not in LRH_PRESETS:
        raise ValueError(f"unknown LRH preset {name!r}; expected one of {tuple(LRH_PRESETS)}")
    key = name.strip().lower()
    entry = LRH_PRESETS[key]
    pos_a, neg_a = entry["template_a"]
    pos_b, neg_b = entry["template_b"]
    return {
        "name": key,
        "description": entry["description"],
        "pos_a": list(pos_a),
        "neg_a": list(neg_a),
        "pos_b": list(pos_b),
        "neg_b": list(neg_b),
    }


def safe_cohens_d_arr(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size + neg.size < 3:
        return 0.0
    d = cohens_d(pos, neg)
    return 0.0 if not math.isfinite(d) else float(d)


def label_perm_p(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Exact Fisher-Pitman upper-tail label permutation p-value (monotone-equivalent to Cohen's d)."""
    obs = float(pos_scores.mean() - neg_scores.mean())
    combined = np.concatenate([pos_scores, neg_scores])
    n_pos = int(pos_scores.size)
    n_tot = int(combined.size)
    nulls = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n_tot)
        p_grp = combined[perm[:n_pos]]
        n_grp = combined[perm[n_pos:]]
        nulls[i] = float(p_grp.mean() - n_grp.mean())
    return empirical_p_upper(obs, nulls)


def clean_unique_prompt_seq(
    seq: Sequence[str],
    name: str,
    *,
    warnings: list[str],
    require_min_unique: int = 1,
) -> list[str]:
    """Validate a prompt sequence: reject bare str/bytes, deduplicate strings, and enforce minimum unique count."""
    if isinstance(seq, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings, not a bare {type(seq).__name__}")
    if not isinstance(seq, Sequence):
        raise TypeError(f"{name} must be a sequence of strings, got {type(seq).__name__}")
    raw = list(seq)
    cleaned: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name}[{idx}] must be a non-empty string")
        cleaned.append(item)
    unique = list(dict.fromkeys(cleaned))
    if len(unique) < len(cleaned):
        n_dup = len(cleaned) - len(unique)
        warnings.append(
            f"Deduplicated {n_dup} duplicate prompt string(s) in {name} before splitting to prevent TRAIN/EVAL leakage."
        )
    if len(unique) < require_min_unique:
        raise ValueError(
            f"{name} requires at least {require_min_unique} unique non-empty prompt string(s), got {len(unique)}"
        )
    return unique


def split_pos_neg(
    pos: Sequence[str],
    neg: Sequence[str],
    train_frac: float,
    rng: np.random.Generator,
) -> tuple[list[str], list[str], list[str], list[str]]:
    if len(pos) < 4 or len(neg) < 4:
        raise ValueError(
            f"need at least 4 unique positive and 4 unique negative prompts for a >=2/split train/eval partition "
            f"(got {len(pos)} pos, {len(neg)} neg)"
        )
    overlap = set(pos) & set(neg)
    if overlap:
        raise ValueError(
            f"pos_texts and neg_texts share {len(overlap)} identical prompt string(s); classes must be strictly disjoint"
        )
    n_pos_tr = int(round(len(pos) * train_frac))
    n_neg_tr = int(round(len(neg) * train_frac))
    if n_pos_tr < 2 or (len(pos) - n_pos_tr) < 2 or n_neg_tr < 2 or (len(neg) - n_neg_tr) < 2:
        raise ValueError(
            f"train_frac={train_frac:g} leaves fewer than 2 unique prompts in TRAIN or EVAL "
            f"(pos: {n_pos_tr}/{len(pos) - n_pos_tr}, neg: {n_neg_tr}/{len(neg) - n_neg_tr})"
        )
    pos_ord = rng.permutation(len(pos)).tolist()
    neg_ord = rng.permutation(len(neg)).tolist()
    return (
        [pos[i] for i in pos_ord[:n_pos_tr]],
        [pos[i] for i in pos_ord[n_pos_tr:]],
        [neg[i] for i in neg_ord[:n_neg_tr]],
        [neg[i] for i in neg_ord[n_neg_tr:]],
    )


def chunked_js_mean(
    h: ModelHandle,
    hs_a: torch.Tensor,
    hs_b: torch.Tensor,
    *,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> float:
    n = int(hs_a.shape[0])
    if n == 0:
        raise ValueError("no positions selected to score")
    parts: list[torch.Tensor] = []
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        lp_a = torch.log_softmax(unembed_rows(h, hs_a[r0:r1]), dim=-1)
        lp_b = torch.log_softmax(unembed_rows(h, hs_b[r0:r1]), dim=-1)
        parts.append(jensen_shannon_rows(lp_a, lp_b).double().cpu())
    val = float(torch.cat(parts, dim=0).mean())
    check_finite(val)
    return val


@dataclass(frozen=True)
class LRHAuditResult:
    """4-axis Linear Representation Hypothesis decomposition: Read vs Erase vs Steer vs Cross-Template."""

    model: str
    family: str
    dtype: str
    features_mode: str
    preset: str
    layer: int
    position: str
    dose: float
    alpha: float
    train_frac: float
    n_pos_train: int
    n_neg_train: int
    n_pos_eval: int
    n_neg_eval: int
    train_split_sha256: str
    eval_split_sha256: str
    direction_norm: float
    # Axis 1: READ
    train_auroc: float
    read_auroc: float
    read_cohens_d: float
    rank_read: int
    p_read: float
    p_read_holm: float
    # Axis 2: ERASE
    erase_proj_drop: float
    erase_target_kl: float
    erase_collateral_kl: float
    erase_selectivity: float
    p_erase_target: float
    p_erase_target_holm: float
    p_erase_selectivity: float
    p_erase_selectivity_holm: float
    # Axis 3: STEER
    steer_pos_kl: float
    steer_neg_kl: float
    steer_mean_kl: float
    steer_bidirectional_js: float
    steer_proj_shift_pos: float
    steer_proj_shift_neg: float
    steer_monotonic: bool
    rank_steer_kl: int
    p_steer_kl: float
    p_steer_kl_holm: float
    rank_steer_shift: int
    p_steer_shift: float
    p_steer_shift_holm: float
    # Axis 4: CROSS-TEMPLATE INVARIANCE
    has_template_b: bool
    template_b_train_sha256: str | None
    template_b_eval_sha256: str | None
    cross_template_cosine: float | None
    transfer_auroc_a_to_b: float | None
    transfer_auroc_b_to_a: float | None
    p_transfer_a_to_b: float | None
    p_transfer_a_to_b_holm: float | None
    p_transfer_b_to_a: float | None
    p_transfer_b_to_a_holm: float | None
    # Verdict matrix
    verdict_matrix: dict[str, bool | None]
    lrh_dissociation: bool
    # Provenance
    n_controls: int
    n_perm: int
    seed: int
    warnings: list[str]
    caveat: str
    # Primary 4-axis Holm summary, power metadata, and optional orthogonal diagnostic
    p_erase: float = 1.0
    p_erase_holm: float = 1.0
    p_steer: float = 1.0
    p_steer_holm: float = 1.0
    p_cross_template: float | None = None
    p_cross_template_holm: float | None = None
    axis_power: dict[str, dict[str, Any]] = field(default_factory=dict)
    power_sufficient: bool = False
    exploratory: bool = False
    calibration_null: str = "exchangeable_label_permutation"
    p_erase_vs_orthogonal: float | None = None
    orthogonal_diagnostic: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "features"
        return d



def _validate_and_resolve_lrh_inputs(
    h: ModelHandle,
    layer: int,
    *,
    preset: str | None,
    pos_texts: Sequence[str] | None,
    neg_texts: Sequence[str] | None,
    pos_template_b: Sequence[str] | None,
    neg_template_b: Sequence[str] | None,
    collateral_texts: Sequence[str] | None,
    dose: float,
    n_controls: int,
    n_perm: int,
    alpha: float,
    train_frac: float,
    seed: int,
    position: str,
    allow_overlap: bool,
    include_orthogonal_diagnostic: bool,
    warnings: list[str],
) -> dict[str, Any]:
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    layer_i = int(layer)
    if not 0 <= layer_i < h.n_layers:
        raise IndexError(f"layer {layer_i} out of range [0, {h.n_layers})")
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if isinstance(dose, bool) or not (isinstance(dose, (int, float, np.integer, np.floating)) and math.isfinite(dose) and float(dose) > 0.0):
        raise ValueError(f"dose must be a positive finite float, got {dose!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or int(n_perm) < 1:
        raise ValueError(f"n_perm must be an integer >= 1, got {n_perm!r}")
    if isinstance(alpha, bool) or not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if isinstance(train_frac, bool) or not (isinstance(train_frac, (int, float)) and 0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(allow_overlap, bool):
        raise TypeError(f"allow_overlap must be a bool, got {type(allow_overlap).__name__}")
    if not isinstance(include_orthogonal_diagnostic, bool):
        raise TypeError(
            f"include_orthogonal_diagnostic must be a bool, got {type(include_orthogonal_diagnostic).__name__}"
        )

    if preset is not None:
        if pos_texts is not None or neg_texts is not None:
            raise ValueError("give either preset or pos_texts/neg_texts, not both")
        p_data = get_lrh_preset(preset)
        pos_a_in: Sequence[str] = p_data["pos_a"]
        neg_a_in: Sequence[str] = p_data["neg_a"]
        if (pos_template_b is None) != (neg_template_b is None):
            raise ValueError("pos_template_b and neg_template_b must either both be provided or both be omitted")
        pos_b_in: Sequence[str] | None = pos_template_b if pos_template_b is not None else p_data["pos_b"]
        neg_b_in: Sequence[str] | None = neg_template_b if neg_template_b is not None else p_data["neg_b"]
        preset_name = p_data["name"]
    else:
        if pos_texts is None or neg_texts is None:
            raise ValueError("give both pos_texts and neg_texts, or pass preset=...")
        pos_a_in, neg_a_in = pos_texts, neg_texts
        pos_b_in, neg_b_in = pos_template_b, neg_template_b
        preset_name = "custom"

    if (pos_b_in is None) != (neg_b_in is None):
        raise ValueError("pos_template_b and neg_template_b must either both be provided or both be omitted")

    pos_a = clean_unique_prompt_seq(pos_a_in, "pos_texts", warnings=warnings, require_min_unique=4)
    neg_a = clean_unique_prompt_seq(neg_a_in, "neg_texts", warnings=warnings, require_min_unique=4)

    has_b = pos_b_in is not None and neg_b_in is not None
    pos_b: list[str] = []
    neg_b: list[str] = []
    exploratory = False
    if has_b:
        assert pos_b_in is not None and neg_b_in is not None
        pos_b = clean_unique_prompt_seq(pos_b_in, "pos_template_b", warnings=warnings, require_min_unique=4)
        neg_b = clean_unique_prompt_seq(neg_b_in, "neg_template_b", warnings=warnings, require_min_unique=4)
        ab_overlap = (set(pos_a) | set(neg_a)) & (set(pos_b) | set(neg_b))
        if ab_overlap:
            if not allow_overlap:
                raise ValueError(
                    f"Template A and Template B share {len(ab_overlap)} overlapping prompt string(s); "
                    "pass disjoint templates or allow_overlap=True for exploratory analysis."
                )
            exploratory = True
            warnings.append(
                f"EXPLORATORY: Template A and Template B share {len(ab_overlap)} overlapping prompt string(s) "
                "(allow_overlap=True); all passing verdicts and lrh_dissociation are blocked."
            )

    col_txts = (
        clean_unique_prompt_seq(collateral_texts, "collateral_texts", warnings=warnings, require_min_unique=1)
        if collateral_texts is not None
        else heldout_passages(0, max_chars=100)[:6]
    )
    return {
        "layer_i": layer_i,
        "preset_name": preset_name,
        "pos_a": pos_a,
        "neg_a": neg_a,
        "has_b": has_b,
        "pos_b": pos_b,
        "neg_b": neg_b,
        "exploratory": exploratory,
        "col_txts": col_txts,
        "dose_f": float(dose),
        "nc_i": int(n_controls),
        "np_i": int(n_perm),
        "alpha_f": float(alpha),
        "seed_i": int(seed),
    }


def _sample_train_perm_dirs(
    r_pos_tr: torch.Tensor,
    r_neg_tr: torch.Tensor,
    nc_i: int,
    s_perm_dirs: np.random.SeedSequence,
    warnings: list[str],
) -> list[torch.Tensor | None]:
    r_tr_all = torch.cat([r_pos_tr, r_neg_tr], dim=0)
    n_p_tr = int(r_pos_tr.shape[0])
    n_tr_tot = int(r_tr_all.shape[0])
    n_label_comb = math.comb(n_tr_tot, n_p_tr)
    if n_label_comb < nc_i:
        warnings.append(
            f"TRAIN label-permutation pool has C({n_tr_tot}, {n_p_tr})={n_label_comb} partitions (< n_controls={nc_i}); "
            "duplicate null directions reduce effective causal null resolution."
        )
    rng_perm_dirs = np.random.default_rng(s_perm_dirs)
    perm_dirs: list[torch.Tensor | None] = []
    for _ in range(nc_i):
        perm_idx = rng_perm_dirs.permutation(n_tr_tot)
        p_idx = torch.as_tensor(perm_idx[:n_p_tr], dtype=torch.long)
        n_idx = torch.as_tensor(perm_idx[n_p_tr:], dtype=torch.long)
        diff_p = r_tr_all[p_idx].mean(dim=0) - r_tr_all[n_idx].mean(dim=0)
        dn_p = float(torch.linalg.vector_norm(diff_p))
        perm_dirs.append(diff_p / dn_p if (math.isfinite(dn_p) and dn_p > 1e-12) else None)
    return perm_dirs


def _lrh_erase_axis(
    h: ModelHandle,
    layer_i: int,
    u_read: torch.Tensor,
    r_ev_all: torch.Tensor,
    ev_batch: dict[str, torch.Tensor],
    ev_sel: torch.Tensor,
    col_batch: dict[str, torch.Tensor],
    col_sel: torch.Tensor,
    hs_clean: torch.Tensor,
    hs_col_clean: torch.Tensor,
    perm_dirs: Sequence[torch.Tensor | None],
    *,
    eval_all: list[str],
    col_txts: list[str],
    position: str,
    nc_i: int,
    chunk_rows: int,
    include_orthogonal_diagnostic: bool,
    s_orth_diag: np.random.SeedSequence,
) -> dict[str, Any]:
    proj_before = (r_ev_all @ u_read).numpy()
    rms_before = float(np.sqrt(np.mean(proj_before ** 2)))
    iv_erase = ResidProjectOut(layer_i, u_read, strength=1.0)
    with intervene(h, [iv_erase]):
        cap_erased = capture_activations(h, ev_batch, resid=[layer_i], clean=False)
    r_ev_erased = select_position_vecs(cap_erased["resid"][layer_i], cap_erased["mask"], position)
    rms_after = float(np.sqrt(np.mean((r_ev_erased @ u_read).numpy() ** 2)))
    erase_proj_drop = float(1.0 - rms_after / rms_before) if rms_before > 1e-12 else 0.0

    hs_ev_erased = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[iv_erase])
    hs_col_erased = hidden_with_resid_transform(h, col_batch, col_sel, ivs=[iv_erase])
    erase_target_kl = float(chunked_kl_rows(h, hs_clean, hs_ev_erased, chunk_rows=chunk_rows).mean())
    erase_collateral_kl = float(chunked_kl_rows(h, hs_col_clean, hs_col_erased, chunk_rows=chunk_rows).mean())
    erase_selectivity = float(erase_target_kl / max(erase_collateral_kl, 1e-8))

    ctrl_t_kls: list[float] = []
    ctrl_sels: list[float] = []
    for u_perm in perm_dirs:
        if u_perm is None:
            ctrl_t_kls.append(0.0)
            ctrl_sels.append(0.0)
            continue
        iv_p = ResidProjectOut(layer_i, u_perm, strength=1.0)
        hs_ev_p = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[iv_p])
        hs_col_p = hidden_with_resid_transform(h, col_batch, col_sel, ivs=[iv_p])
        t_kl_p = float(chunked_kl_rows(h, hs_clean, hs_ev_p, chunk_rows=chunk_rows).mean())
        c_kl_p = float(chunked_kl_rows(h, hs_col_clean, hs_col_p, chunk_rows=chunk_rows).mean())
        ctrl_t_kls.append(t_kl_p)
        ctrl_sels.append(float(t_kl_p / max(c_kl_p, 1e-8)))

    _, p_er_t = empirical_p_upper(erase_target_kl, ctrl_t_kls)
    _, p_er_s = empirical_p_upper(erase_selectivity, ctrl_sels)
    p_erase = float(max(p_er_t, p_er_s))

    p_erase_vs_orth: float | None = None
    orth_diag: dict[str, Any] | None = None
    if include_orthogonal_diagnostic:
        er_orth = causal_erasure_test(
            h, u_read, layer=layer_i, target_texts=eval_all, collateral_texts=col_txts, n_controls=nc_i,
            strength=1.0, seed=int(s_orth_diag.generate_state(1)[0]), position=position, chunk_rows=chunk_rows,
        )
        p_erase_vs_orth = float(er_orth.p_selectivity)
        orth_diag = {
            "n_controls": nc_i,
            "p_erase_target_vs_orthogonal": float(er_orth.p_target_kl),
            "p_erase_selectivity_vs_orthogonal": float(er_orth.p_selectivity),
            "note": "Secondary geometric Haar-orthogonal diagnostic; primary inference uses exchangeable label permutations.",
        }

    return {
        "erase_proj_drop": erase_proj_drop,
        "erase_target_kl": erase_target_kl,
        "erase_collateral_kl": erase_collateral_kl,
        "erase_selectivity": erase_selectivity,
        "p_er_t": float(p_er_t),
        "p_er_s": float(p_er_s),
        "p_erase": p_erase,
        "p_erase_vs_orth": p_erase_vs_orth,
        "orth_diag": orth_diag,
    }


def _lrh_steer_axis(
    h: ModelHandle,
    layer_i: int,
    u_read: torch.Tensor,
    ev_batch: dict[str, torch.Tensor],
    ev_sel: torch.Tensor,
    hs_clean: torch.Tensor,
    perm_dirs: Sequence[torch.Tensor | None],
    *,
    dose_f: float,
    chunk_rows: int,
) -> dict[str, Any]:
    hs_pos = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_read, scale=dose_f, units="resid")])
    hs_neg = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_read, scale=-dose_f, units="resid")])

    steer_pos_kl = float(chunked_kl_rows(h, hs_clean, hs_pos, chunk_rows=chunk_rows).mean())
    steer_neg_kl = float(chunked_kl_rows(h, hs_clean, hs_neg, chunk_rows=chunk_rows).mean())
    steer_mean_kl = 0.5 * (steer_pos_kl + steer_neg_kl)
    steer_bidir_js = chunked_js_mean(h, hs_pos, hs_neg, chunk_rows=chunk_rows)

    r_clean_fin = hs_clean.detach().double().cpu()
    shift_pos = float(((hs_pos.detach().double().cpu() - r_clean_fin) @ u_read).mean())
    shift_neg = float(((hs_neg.detach().double().cpu() - r_clean_fin) @ u_read).mean())
    steer_mono = bool(shift_pos > 0.0 and shift_neg < 0.0)

    ctrl_steer_kls: list[float] = []
    ctrl_steer_shifts: list[float] = []
    for u_perm in perm_dirs:
        if u_perm is None:
            ctrl_steer_kls.append(0.0)
            ctrl_steer_shifts.append(0.0)
            continue
        hs_wp = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_perm, scale=dose_f, units="resid")])
        hs_wn = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_perm, scale=-dose_f, units="resid")])
        kl_p = float(chunked_kl_rows(h, hs_clean, hs_wp, chunk_rows=chunk_rows).mean())
        kl_n = float(chunked_kl_rows(h, hs_clean, hs_wn, chunk_rows=chunk_rows).mean())
        ctrl_steer_kls.append(0.5 * (kl_p + kl_n))
        ctrl_steer_shifts.append(chunked_js_mean(h, hs_wp, hs_wn, chunk_rows=chunk_rows))

    r_st_kl, p_st_kl = empirical_p_upper(steer_mean_kl, ctrl_steer_kls)
    r_st_sh, p_st_sh = empirical_p_upper(steer_bidir_js, ctrl_steer_shifts)
    return {
        "steer_pos_kl": steer_pos_kl,
        "steer_neg_kl": steer_neg_kl,
        "steer_mean_kl": steer_mean_kl,
        "steer_bidir_js": steer_bidir_js,
        "shift_pos": shift_pos,
        "shift_neg": shift_neg,
        "steer_mono": steer_mono,
        "r_st_kl": int(r_st_kl),
        "p_st_kl": float(p_st_kl),
        "r_st_sh": int(r_st_sh),
        "p_st_sh": float(p_st_sh),
        "p_steer": float(max(p_st_kl, p_st_sh)),
    }


def _lrh_cross_template_axis(
    h: ModelHandle,
    layer_i: int,
    u_read: torch.Tensor,
    r_pos_ev: torch.Tensor,
    r_neg_ev: torch.Tensor,
    pos_b: list[str],
    neg_b: list[str],
    *,
    train_frac: float,
    position: str,
    np_i: int,
    s_split_b: np.random.SeedSequence,
    s_perm_ab: np.random.SeedSequence,
    s_perm_ba: np.random.SeedSequence,
) -> dict[str, Any]:
    pos_b_tr, pos_b_ev, neg_b_tr, neg_b_ev = split_pos_neg(
        pos_b, neg_b, float(train_frac), np.random.default_rng(s_split_b)
    )
    r_b_pos_tr = capture_resid_vecs(h, pos_b_tr, layer_i, position)
    r_b_neg_tr = capture_resid_vecs(h, neg_b_tr, layer_i, position)
    diff_b = r_b_pos_tr.mean(dim=0) - r_b_neg_tr.mean(dim=0)
    norm_b = float(torch.linalg.vector_norm(diff_b))
    if not math.isfinite(norm_b) or norm_b <= 1e-12:
        raise ValueError(f"Template B train mean-difference at layer {layer_i} has near-zero norm ({norm_b:.3e})")
    u_b = diff_b / norm_b

    r_b_pos_ev = capture_resid_vecs(h, pos_b_ev, layer_i, position)
    r_b_neg_ev = capture_resid_vecs(h, neg_b_ev, layer_i, position)
    p_a2b_pos = (r_b_pos_ev @ u_read).numpy()
    p_a2b_neg = (r_b_neg_ev @ u_read).numpy()
    auc_a2b = float(auroc(p_a2b_pos, p_a2b_neg))
    _, p_a2b = label_perm_p(p_a2b_pos, p_a2b_neg, np_i, np.random.default_rng(s_perm_ab))

    p_b2a_pos = (r_pos_ev @ u_b).numpy()
    p_b2a_neg = (r_neg_ev @ u_b).numpy()
    auc_b2a = float(auroc(p_b2a_pos, p_b2a_neg))
    _, p_b2a = label_perm_p(p_b2a_pos, p_b2a_neg, np_i, np.random.default_rng(s_perm_ba))
    return {
        "tb_train_sha": split_sha256(pos_b_tr, neg_b_tr),
        "tb_eval_sha": split_sha256(pos_b_ev, neg_b_ev),
        "cross_cos": float(u_read @ u_b),
        "auc_a2b": auc_a2b,
        "auc_b2a": auc_b2a,
        "p_a2b": float(p_a2b),
        "p_b2a": float(p_b2a),
        "p_cross": float(max(p_a2b, p_b2a)),
    }


def _lrh_holm_power_and_verdicts(
    *,
    p_read: float,
    p_erase: float,
    p_steer: float,
    p_cross: float | None,
    read_auc: float,
    erase_proj_drop: float,
    steer_mono: bool,
    cross_cos: float | None,
    has_b: bool,
    exploratory: bool,
    nc_i: int,
    np_i: int,
    alpha_f: float,
    warnings: list[str],
) -> dict[str, Any]:
    axis_null_counts: dict[str, int] = {"read": np_i, "erase": nc_i, "steer": nc_i}
    primary_raw_ps: list[float] = [float(p_read), p_erase, p_steer]
    if has_b:
        assert p_cross is not None
        axis_null_counts["cross_template"] = np_i
        primary_raw_ps.append(p_cross)

    n_axes = len(primary_raw_ps)
    primary_holm_ps = holm_bonferroni(primary_raw_ps)
    p_read_h, p_erase_h, p_steer_h = float(primary_holm_ps[0]), float(primary_holm_ps[1]), float(primary_holm_ps[2])
    p_cross_h: float | None = float(primary_holm_ps[3]) if has_b else None

    axis_power: dict[str, dict[str, Any]] = {}
    for ax_name, ax_n in axis_null_counts.items():
        min_raw = 1.0 / float(ax_n + 1)
        min_holm = min(1.0, float(n_axes) * min_raw)
        underpowered = bool(min_holm > alpha_f + 1e-12)
        axis_power[ax_name] = {
            "n_null": int(ax_n),
            "min_attainable_p_raw": min_raw,
            "min_attainable_p_holm": min_holm,
            "underpowered": underpowered,
        }
        if underpowered:
            needed = math.ceil(float(n_axes) / alpha_f) - 1
            warnings.append(
                f"UNDERPOWERED: axis {ax_name!r} has min_attainable_p_holm={min_holm:.4g} > alpha={alpha_f:g} "
                f"(n_null={ax_n}, n_axes={n_axes}); use at least {needed} null draws to make significance reachable."
            )
    power_sufficient = bool(all(not info["underpowered"] for info in axis_power.values()))

    if exploratory:
        read_passes = erase_passes = steer_passes = False
        cross_passes: bool | None = False if has_b else None
    else:
        read_passes = bool(p_read_h <= alpha_f and read_auc > 0.5)
        erase_passes = bool(p_erase_h <= alpha_f and erase_proj_drop > 0.5)
        steer_passes = bool(p_steer_h <= alpha_f and steer_mono)
        if has_b:
            assert p_cross_h is not None and cross_cos is not None
            cross_passes = bool(p_cross_h <= alpha_f and cross_cos > 0.0)
        else:
            cross_passes = None

    verdict_matrix: dict[str, bool | None] = {
        "read_passes": read_passes,
        "erase_passes": erase_passes,
        "steer_passes": steer_passes,
        "cross_template_passes": cross_passes,
    }
    causal_powered = not axis_power["erase"]["underpowered"] and not axis_power["steer"]["underpowered"]
    if exploratory:
        dissociation = False
    elif read_passes and not (erase_passes and steer_passes):
        if causal_powered:
            dissociation = True
        else:
            dissociation = False
            warnings.append(
                "UNDERPOWERED: causal axes (erase/steer) have min_attainable_p_holm > alpha; "
                "lrh_dissociation is forced to False rather than claiming a dissociation without causal power."
            )
    else:
        dissociation = False

    return {
        "n_axes": n_axes,
        "p_read_h": p_read_h,
        "p_erase_h": p_erase_h,
        "p_steer_h": p_steer_h,
        "p_cross_h": p_cross_h,
        "axis_power": axis_power,
        "power_sufficient": power_sufficient,
        "verdict_matrix": verdict_matrix,
        "dissociation": dissociation,
    }


def audit_linear_representation(
    h: ModelHandle,
    layer: int,
    *,
    preset: str | None = None,
    pos_texts: Sequence[str] | None = None,
    neg_texts: Sequence[str] | None = None,
    pos_template_b: Sequence[str] | None = None,
    neg_template_b: Sequence[str] | None = None,
    collateral_texts: Sequence[str] | None = None,
    dose: float = 1.0,
    n_controls: int = 79,
    n_perm: int = 99,
    alpha: float = 0.05,
    train_frac: float = 0.5,
    seed: int = 0,
    position: str = "last",
    chunk_rows: int = UNEMBED_ROW_CHUNK,
    allow_overlap: bool = False,
    include_orthogonal_diagnostic: bool = False,
) -> LRHAuditResult:
    """Decouple Read vs Erase vs Steer vs Cross-Template claims for a linear concept direction at ``layer``.

    Operationalizes the 4-axis LRH falsification protocol with strict unique-prompt TRAIN/EVAL separation,
    exchangeable TRAIN label-permutation nulls for ERASE and STEER (preventing Haar-orthogonal false-positive
    inflation under residual anisotropy), 4-axis Holm-Bonferroni FWER control, explicit statistical power guards
    (``min_attainable_p_holm <= alpha``), and power-gated ``lrh_dissociation``.
    """
    warnings: list[str] = []
    cfg = _validate_and_resolve_lrh_inputs(
        h, layer, preset=preset, pos_texts=pos_texts, neg_texts=neg_texts,
        pos_template_b=pos_template_b, neg_template_b=neg_template_b, collateral_texts=collateral_texts,
        dose=dose, n_controls=n_controls, n_perm=n_perm, alpha=alpha, train_frac=train_frac,
        seed=seed, position=position, allow_overlap=allow_overlap,
        include_orthogonal_diagnostic=include_orthogonal_diagnostic, warnings=warnings,
    )
    layer_i, preset_name = cfg["layer_i"], cfg["preset_name"]
    dose_f, nc_i, np_i, alpha_f, seed_i = cfg["dose_f"], cfg["nc_i"], cfg["np_i"], cfg["alpha_f"], cfg["seed_i"]
    has_b, exploratory = cfg["has_b"], cfg["exploratory"]

    ss = np.random.SeedSequence(seed_i)
    s_split_a, s_perm_read, s_perm_dirs, s_orth_diag, s_split_b, s_perm_ab, s_perm_ba = ss.spawn(7)

    pos_tr, pos_ev, neg_tr, neg_ev = split_pos_neg(
        cfg["pos_a"], cfg["neg_a"], float(train_frac), np.random.default_rng(s_split_a)
    )
    train_sha, eval_sha = split_sha256(pos_tr, neg_tr), split_sha256(pos_ev, neg_ev)

    r_pos_tr = capture_resid_vecs(h, pos_tr, layer_i, position)
    r_neg_tr = capture_resid_vecs(h, neg_tr, layer_i, position)
    diff_a = r_pos_tr.mean(dim=0) - r_neg_tr.mean(dim=0)
    dir_norm = float(torch.linalg.vector_norm(diff_a))
    if not math.isfinite(dir_norm) or dir_norm <= 1e-12:
        raise ValueError(f"train mean-difference vector at layer {layer_i} has near-zero norm ({dir_norm:.3e})")
    u_read = diff_a / dir_norm
    train_auc = float(auroc((r_pos_tr @ u_read).numpy(), (r_neg_tr @ u_read).numpy()))
    perm_dirs = _sample_train_perm_dirs(r_pos_tr, r_neg_tr, nc_i, s_perm_dirs, warnings)

    r_pos_ev = capture_resid_vecs(h, pos_ev, layer_i, position)
    r_neg_ev = capture_resid_vecs(h, neg_ev, layer_i, position)
    ev_pos_proj, ev_neg_proj = (r_pos_ev @ u_read).numpy(), (r_neg_ev @ u_read).numpy()
    read_auc = float(auroc(ev_pos_proj, ev_neg_proj))
    read_d = safe_cohens_d_arr(ev_pos_proj, ev_neg_proj)
    rank_read, p_read = label_perm_p(ev_pos_proj, ev_neg_proj, np_i, np.random.default_rng(s_perm_read))

    eval_all = pos_ev + neg_ev
    ev_batch = h.model_inputs(eval_all)
    ev_sel = last_token_sel(ev_batch["attention_mask"])
    hs_clean = hidden_with_resid_transform(h, ev_batch, ev_sel)
    col_batch = h.model_inputs(cfg["col_txts"])
    col_sel = next_token_sel(col_batch["attention_mask"])
    hs_col_clean = hidden_with_resid_transform(h, col_batch, col_sel)

    er = _lrh_erase_axis(
        h, layer_i, u_read, torch.cat([r_pos_ev, r_neg_ev], dim=0), ev_batch, ev_sel, col_batch, col_sel,
        hs_clean, hs_col_clean, perm_dirs, eval_all=eval_all, col_txts=cfg["col_txts"], position=position,
        nc_i=nc_i, chunk_rows=chunk_rows, include_orthogonal_diagnostic=include_orthogonal_diagnostic,
        s_orth_diag=s_orth_diag,
    )
    st = _lrh_steer_axis(
        h, layer_i, u_read, ev_batch, ev_sel, hs_clean, perm_dirs, dose_f=dose_f, chunk_rows=chunk_rows
    )
    xb: dict[str, Any] = (
        _lrh_cross_template_axis(
            h, layer_i, u_read, r_pos_ev, r_neg_ev, cfg["pos_b"], cfg["neg_b"], train_frac=float(train_frac),
            position=position, np_i=np_i, s_split_b=s_split_b, s_perm_ab=s_perm_ab, s_perm_ba=s_perm_ba,
        )
        if has_b
        else {"tb_train_sha": None, "tb_eval_sha": None, "cross_cos": None, "auc_a2b": None,
              "auc_b2a": None, "p_a2b": None, "p_b2a": None, "p_cross": None}
    )

    hv = _lrh_holm_power_and_verdicts(
        p_read=float(p_read), p_erase=er["p_erase"], p_steer=st["p_steer"], p_cross=xb["p_cross"],
        read_auc=read_auc, erase_proj_drop=er["erase_proj_drop"], steer_mono=st["steer_mono"],
        cross_cos=xb["cross_cos"], has_b=has_b, exploratory=exploratory, nc_i=nc_i, np_i=np_i,
        alpha_f=alpha_f, warnings=warnings,
    )
    check_finite(
        dir_norm, train_auc, read_auc, read_d, er["erase_proj_drop"], er["erase_target_kl"],
        er["erase_collateral_kl"], er["erase_selectivity"], st["steer_pos_kl"], st["steer_neg_kl"],
        st["steer_mean_kl"], st["steer_bidir_js"], st["shift_pos"], st["shift_neg"],
    )

    cross_txt = (
        f"Cross-template: cos={xb['cross_cos']:+.3f}, A->B AUROC={xb['auc_a2b']:.3f}, B->A AUROC={xb['auc_b2a']:.3f} "
        f"(p={xb['p_cross']:.3g}, Holm p={hv['p_cross_h']:.3g}). "
        if has_b
        else "Cross-template: omitted (no Template B provided). "
    )
    caveat = (
        f"4-axis LRH decomposition at L{layer_i} ({preset_name}, {position}, dose={dose_f:g} resid) on {h.name} "
        f"({h.dtype}), calibrated via exchangeable TRAIN label permutations across {hv['n_axes']} primary axes. "
        f"Read AUROC={read_auc:.3f} (Holm p={hv['p_read_h']:.3g}); Erase drop={er['erase_proj_drop']:.1%}, "
        f"sel={er['erase_selectivity']:.3g} (p={er['p_erase']:.3g}, Holm p={hv['p_erase_h']:.3g}); Steer mean KL="
        f"{st['steer_mean_kl']:.4g}, monotonic={st['steer_mono']} (p={st['p_steer']:.3g}, Holm p={hv['p_steer_h']:.3g}). "
        f"{cross_txt}Power sufficient={hv['power_sufficient']}, Dissociation={hv['dissociation']}. {EXPLORATORY}"
    )

    return LRHAuditResult(
        model=h.name, family=h.family, dtype=str(h.dtype).replace("torch.", ""), features_mode="lrh",
        preset=preset_name, layer=layer_i, position=position, dose=dose_f, alpha=alpha_f,
        train_frac=float(train_frac), n_pos_train=len(pos_tr), n_neg_train=len(neg_tr),
        n_pos_eval=len(pos_ev), n_neg_eval=len(neg_ev), train_split_sha256=train_sha, eval_split_sha256=eval_sha,
        direction_norm=dir_norm, train_auroc=train_auc, read_auroc=read_auc, read_cohens_d=read_d,
        rank_read=int(rank_read), p_read=float(p_read), p_read_holm=hv["p_read_h"],
        erase_proj_drop=er["erase_proj_drop"], erase_target_kl=er["erase_target_kl"],
        erase_collateral_kl=er["erase_collateral_kl"], erase_selectivity=er["erase_selectivity"],
        p_erase_target=er["p_er_t"], p_erase_target_holm=hv["p_erase_h"],
        p_erase_selectivity=er["p_er_s"], p_erase_selectivity_holm=hv["p_erase_h"],
        steer_pos_kl=st["steer_pos_kl"], steer_neg_kl=st["steer_neg_kl"], steer_mean_kl=st["steer_mean_kl"],
        steer_bidirectional_js=st["steer_bidir_js"], steer_proj_shift_pos=st["shift_pos"],
        steer_proj_shift_neg=st["shift_neg"], steer_monotonic=st["steer_mono"],
        rank_steer_kl=st["r_st_kl"], p_steer_kl=st["p_st_kl"], p_steer_kl_holm=hv["p_steer_h"],
        rank_steer_shift=st["r_st_sh"], p_steer_shift=st["p_st_sh"], p_steer_shift_holm=hv["p_steer_h"],
        has_template_b=has_b, template_b_train_sha256=xb["tb_train_sha"], template_b_eval_sha256=xb["tb_eval_sha"],
        cross_template_cosine=xb["cross_cos"], transfer_auroc_a_to_b=xb["auc_a2b"],
        transfer_auroc_b_to_a=xb["auc_b2a"], p_transfer_a_to_b=xb["p_a2b"],
        p_transfer_a_to_b_holm=hv["p_cross_h"], p_transfer_b_to_a=xb["p_b2a"],
        p_transfer_b_to_a_holm=hv["p_cross_h"], verdict_matrix=hv["verdict_matrix"],
        lrh_dissociation=hv["dissociation"], n_controls=nc_i, n_perm=np_i, seed=seed_i,
        warnings=warnings, caveat=caveat, p_erase=er["p_erase"], p_erase_holm=hv["p_erase_h"],
        p_steer=st["p_steer"], p_steer_holm=hv["p_steer_h"], p_cross_template=xb["p_cross"],
        p_cross_template_holm=hv["p_cross_h"], axis_power=hv["axis_power"],
        power_sufficient=hv["power_sufficient"], exploratory=exploratory,
        calibration_null="exchangeable_label_permutation",
        p_erase_vs_orthogonal=er["p_erase_vs_orth"], orthogonal_diagnostic=er["orth_diag"],
    )
