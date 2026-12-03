"""Pipeline orchestrator -- SMILES -> PredictionResult.

Thin coordination layer that wires predict, engine, ml, and pk
together.  All logic lives in the sub-layers; this module only
calls them in the right order and combines results.
"""

from __future__ import annotations

import functools
import logging
import math
import numbers
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from sisyphus.core import (
    Distribution,
    DrugOnGraph,
    EngineSimulation,
    HumanIVMeasurement,
    PKEndpoints,
    PredictionResult,
    SimResult,
)
from sisyphus.engine.contracts import FuCorrectionContractError
from sisyphus.resources import artifact_provenance, get_resource_config

if TYPE_CHECKING:
    from sisyphus.predict.adme import MeasuredADMEInput

class Route(str, Enum):
    """Supported administration routes; plain route strings remain valid."""

    ORAL = "oral"
    IV = "iv"


logger = logging.getLogger(__name__)

_RESOURCES = get_resource_config()
PRIMARY_SIMULATION_HORIZON_H = 24.0
PRIMARY_OBSERVATION_NODE = "venous_blood"


@functools.lru_cache(maxsize=1)
def _development_residual_q90_meta() -> float | None:
    """Development-residual 90% half-width (log10) for the oral meta track.

    The underlying residuals are not independent of every fitted component, so
    this artifact is deliberately not described as split conformal. Returns None
    when the artifact is absent or no longer matches the model stack.
    """
    from sisyphus.validation.holdout_contract import verify_development_residual_interval

    try:
        return verify_development_residual_interval(_RESOURCES.root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Development residual interval unavailable: %s", exc)
        return None


def _resolve_observation_node(
    drug: DrugOnGraph, base_node: str = PRIMARY_OBSERVATION_NODE
) -> str:
    """Resolve which graph node to read PK from, accounting for active species.

    Returns ``base_node + ACTIVE_SUFFIX`` if the drug has an active metabolite
    AND ``observation_species == "active"``; otherwise returns ``base_node``.
    """
    from sisyphus.graph.builder import ACTIVE_SUFFIX
    if drug.active_metabolite is not None and drug.observation_species == "active":
        return base_node + ACTIVE_SUFFIX
    return base_node


def _adjust_ad_for_prodrug(
    drug: DrugOnGraph, ad_flags: list[str]
) -> tuple[bool, list[str]]:
    """Adjust applicability-domain interpretation for prodrugs.

    - PRODRUG flag + active_metabolite present -> in_domain=True (PRODRUG removed),
      warn "routed via activation".
    - PRODRUG flag + no active_metabolite -> in_domain=False (existing behavior).
    - No PRODRUG flag + active_metabolite present -> in_domain=True (other flags
      may still flip it), warn "non-structural activation".
    - Otherwise -> flags drive in_domain (any flag -> False).

    Returns ``(in_applicability_domain, warnings_list)``.
    """
    warnings: list[str] = []
    flags_for_domain = list(ad_flags)
    has_prodrug = "PRODRUG" in ad_flags
    has_active = drug.active_metabolite is not None

    if has_prodrug and has_active:
        warnings.append(
            f"Prodrug {drug.name!r} routed via activation to "
            f"{drug.active_metabolite.name!r}."
        )
        flags_for_domain = [f for f in ad_flags if f != "PRODRUG"]
    elif has_active and not has_prodrug:
        warnings.append(
            f"Active metabolite declared for {drug.name!r} without "
            "structural prodrug motif; registry override applied."
        )

    in_domain = len(flags_for_domain) == 0
    return in_domain, warnings


# ── Measured-F routing (exposure-scaling) ────────────────────────────────
# F (oral bioavailability) is emergent in the engine (F = fa*Fg*Fh); there is no
# F input to set. A caller-supplied measured F sets the systemic exposure SCALE:
# compute the engine's own oral F via matched oral/IV exposure and scale engine
# Cmax/AUC by F_measured/F_engine. Pipeline-layer only (engine stays identity-
# blind). See docs/_internal/specs/2026-06-03-measured-f-routing-design.md.
_F_K_MIN = 0.05  # clamp bounds on the F-correction factor k, to bound numerical
_F_K_MAX = 50.0  # absurdity when the engine catastrophically mis-calls F.
_F_TAIL_HORIZONS_H = (48, 96, 192, 384, 768)


def _engine_oral_bioavailability(
    compiled, params, drug: DrugOnGraph, oral_sim: SimResult, observation_node: str
) -> float | None:
    """Matched-dose oral/IV AUC ratio after the exposure ratio converges.

    Absolute F concerns total exposure, not an arbitrary 24h slice. Continue
    both 24h trajectories until their cumulative AUC ratio changes by <0.5%
    across two consecutive doublings. If it has not stabilized by 768h, skip
    correction rather than treat a truncated ratio as measured absolute F.
    """
    from sisyphus.engine.solver import _IV_CMAX_DELAY_H, solve
    from sisyphus.pk.nca import auc_trapezoidal

    iv_idx = compiled.state_index.get("venous_blood")
    if iv_idx is None or not oral_sim.solver_success:
        return None
    y0 = np.zeros(compiled.n_states)
    y0[iv_idx] = drug.dose_mg
    iv_sim = solve(compiled, params, y0, t_span=(0, 24), t_min_h=_IV_CMAX_DELAY_H)
    if not iv_sim.solver_success:
        return None
    oral_auc = auc_trapezoidal(oral_sim.time_h, oral_sim.concentrations[observation_node])
    iv_auc = auc_trapezoidal(iv_sim.time_h, iv_sim.concentrations[observation_node])
    if not np.isfinite(oral_auc) or not np.isfinite(iv_auc) or min(oral_auc, iv_auc) <= 0:
        return None
    previous_ratio = oral_auc / iv_auc
    stable_steps = 0
    for end_h in _F_TAIL_HORIZONS_H:
        next_sims = []
        for sim in (oral_sim, iv_sim):
            y0 = np.empty(compiled.n_states)
            for name, idx in compiled.state_index.items():
                y0[idx] = sim.amounts[name][-1]
            next_sim = solve(compiled, params, y0, t_span=(end_h / 2, end_h))
            if not next_sim.solver_success:
                return None
            next_sims.append(next_sim)
        oral_sim, iv_sim = next_sims
        oral_auc += auc_trapezoidal(oral_sim.time_h, oral_sim.concentrations[observation_node])
        iv_auc += auc_trapezoidal(iv_sim.time_h, iv_sim.concentrations[observation_node])
        if not np.isfinite(oral_auc) or not np.isfinite(iv_auc) or min(oral_auc, iv_auc) <= 0:
            return None
        ratio = oral_auc / iv_auc
        stable_steps = stable_steps + 1 if abs(ratio / previous_ratio - 1) < 0.005 else 0
        if stable_steps == 2:
            return ratio
        previous_ratio = ratio
    return None


def _apply_measured_f(
    engine_pk: PKEndpoints, f_engine: float, f_measured: float, f_cv: float
) -> tuple[PKEndpoints, float, bool]:
    """Scale engine Cmax/AUC by k = F_measured/F_engine (clamped).

    f_cv (measurement CV of F) is folded into the Cmax/AUC CV in quadrature.
    Tmax / t_half / cl / vss are unchanged (F sets exposure scale, not shape).
    Returns ``(scaled_pk, k, was_clamped)``.
    """
    import dataclasses
    import math

    k_raw = f_measured / f_engine
    k = min(max(k_raw, _F_K_MIN), _F_K_MAX)
    clamped = not math.isclose(k, k_raw, rel_tol=1e-9)

    def _scale(dist: Distribution | None) -> Distribution | None:
        if dist is None:
            return None
        return Distribution(mean=dist.mean * k, cv=math.sqrt(dist.cv ** 2 + f_cv ** 2))

    scaled = dataclasses.replace(
        engine_pk,
        cmax=_scale(engine_pk.cmax),
        auc_0t=_scale(engine_pk.auc_0t),
        auc_0inf=_scale(engine_pk.auc_0inf),
    )
    return scaled, k, clamped


# Resolve physiology YAML relative to repository root.
# src/sisyphus/pipeline/predict.py -> ../../../../data/physiology
_PHYSIOLOGY_DIR = _RESOURCES.data("physiology")

def _run_engine_track(
    smiles, dose_mg, route, phenotypes, phenotype_scale_overrides, kp_method,
    profile, adme, measured_adme, compute_f_engine, strict, n_mc_samples,
    infusion_duration_min,
):
    """Run deterministic and MC engine simulations, returning state and warnings."""
    from sisyphus.engine.solver import _IV_CMAX_DELAY_H, solve
    from sisyphus.engine.uncertainty import UncertaintyEngine
    from sisyphus.pipeline.context import prepare_simulation_context
    from sisyphus.pk.endpoints import compute_endpoints
    from sisyphus.predict.transporter_db import find_oatp1b1_substrate_name

    warnings_list: list[str] = []
    parameter_cmax_90ci: tuple[float, float] | None = None
    graph = None
    compiled = None
    drug: DrugOnGraph | None = None
    sim_result = None
    observation_node: str | None = None
    phenotype_applied: tuple[tuple[str, str], ...] = ()
    phenotype_unsupported: tuple[tuple[str, str], ...] = ()
    f_correction_k: float | None = None
    # ── Step 2: Engine (PBPK simulation) ─────────────────────────────────
    # Route-conditional Cmax window and simulation path.
    # IV bolus skips t=0 spike (V3); IV infusion routes through
    # regimen.solver for a physically correct zero-order input (V3.1).
    # For non-IV routes t_min_h=0.0 is a no-op (V2-compatible).
    is_infusion = (
        route == Route.IV
        and infusion_duration_min is not None
        and infusion_duration_min > 0.5
    )
    if is_infusion:
        infusion_duration_h = infusion_duration_min / 60.0
        t_min_h = infusion_duration_h + _IV_CMAX_DELAY_H
    else:
        t_min_h = _IV_CMAX_DELAY_H if route == Route.IV else 0.0

    engine_pk: PKEndpoints | None = None
    engine_f_value: float | None = None  # emergent oral F (review #10), opt-in
    try:
        context = prepare_simulation_context(
            smiles,
            dose_mg,
            route,
            phenotypes=phenotypes,
            phenotype_scale_overrides=phenotype_scale_overrides,
            kp_method=kp_method,
            profile=profile,
            adme=adme,
            measured_adme=measured_adme,
            base_yaml=_PHYSIOLOGY_DIR / "reference_man.yaml",
        )
        graph = context.graph
        compiled = context.compiled
        params = context.params
        drug = context.drug
        if context.auto_oatp:
            substrate_name = find_oatp1b1_substrate_name(profile.smiles) or "unknown"
            warnings_list.append(f"oatp1b1:auto_ecm:{substrate_name}")
        phenotype_applied = context.phenotype_report.applied
        if context.fm_source:
            warnings_list.append(f"fm:{context.fm_source}")
        phenotype_unsupported = context.phenotype_report.unsupported
        if phenotype_applied and drug.observation_species == "active":
            warnings_list.append(
                "phenotype:active metabolite uses aggregate clearance; "
                "applied phenotype may not affect observed species"
            )
        if phenotype_unsupported:
            unsupported = ", ".join(tag for tag, _ in phenotype_unsupported)
            if strict:
                raise ValueError(f"Unsupported phenotype tag(s): {unsupported}")
            warnings_list.append(f"phenotype:unsupported={unsupported}")

        if is_infusion:
            from sisyphus.regimen.solver import solve_regimen
            from sisyphus.regimen.types import DosingRegimen
            regimen = DosingRegimen.single_iv(
                dose_mg=drug.dose_mg, duration_h=infusion_duration_h
            )
            sim_result = solve_regimen(
                compiled, params, regimen, t_total_h=PRIMARY_SIMULATION_HORIZON_H
            )
        else:
            y0 = np.zeros(compiled.n_states)
            admin_idx = compiled.state_index[drug.administration_node]
            y0[admin_idx] = drug.dose_mg
            sim_result = solve(
                compiled, params, y0,
                t_span=(0, PRIMARY_SIMULATION_HORIZON_H), t_min_h=t_min_h,
            )

        if sim_result.solver_success:
            _obs_node = _resolve_observation_node(drug)
            observation_node = _obs_node
            engine_pk = compute_endpoints(
                sim_result, observation_node=_obs_node, t_min_h=t_min_h,
                dose_mg=drug.dose_mg, route=route,
            )
            if engine_pk.t_half is not None and engine_pk.auc_0inf is None:
                warnings_list.append(
                    "AUC(0-inf) unavailable: curve has not returned toward baseline"
                )
            logger.info(
                "Engine PK: Cmax=%.4f mg/L, Tmax=%.2f h, AUC=%.4f mg*h/L",
                engine_pk.cmax.mean,
                engine_pk.tmax.mean,
                engine_pk.auc_0t.mean,
            )
            # ── Engine oral F (review #10) ──────────────────────────────────
            # Compute the engine's emergent F_engine ONCE when the caller asks
            # (compute_f_engine) or when measured-F routing needs it. The IV-
            # reference solve runs ONLY then, so the SMILES-only path stays
            # bit-identical. F_engine alone does NOT alter engine_pk (the
            # measured-F routing below does that, separately).
            _wants_measured_f = (
                measured_adme is not None
                and measured_adme.f_bioavail is not None
                and route == Route.ORAL
            )
            _f_eng = None
            if (compute_f_engine or _wants_measured_f) and route == Route.ORAL:
                _f_eng = _engine_oral_bioavailability(
                    compiled, params, drug, sim_result, _obs_node
                )
                if _f_eng is not None and _f_eng > 0:
                    engine_f_value = _f_eng

            # ── Measured-F routing (oral only): scale engine track to caller F ──
            if _wants_measured_f:
                if _f_eng is not None and _f_eng > 0:
                    engine_pk, f_correction_k, _clamped = _apply_measured_f(
                        engine_pk, _f_eng, measured_adme.f_bioavail,
                        measured_adme.f_bioavail_cv,
                    )
                    warnings_list.append(
                        f"measured_adme:f_bioavail={measured_adme.f_bioavail} "
                        f"f_engine={_f_eng:.3f} k={f_correction_k:.2f}"
                        + (" (clamped)" if _clamped else "")
                    )
                    logger.info(
                        "Measured-F: F_engine=%.3f -> F_measured=%.3f (k=%.2f)",
                        _f_eng, measured_adme.f_bioavail, f_correction_k,
                    )
                else:
                    warnings_list.append(
                        "measured_adme:f_bioavail skipped "
                        "(engine F-reference solve unavailable)"
                    )
        else:
            if strict:
                raise RuntimeError("ODE solver did not converge")
            warnings_list.append("ODE solver did not converge")
            logger.warning("ODE solver did not converge")
    except FuCorrectionContractError:
        # WS-2 contract violation (entirely-dropped fu_correction) is a hard
        # contract error — propagate. Genuine engine ValueErrors (compile/solve)
        # fall through to the soft ML-only fallback below.
        raise
    except Exception as e:
        if strict:
            raise
        warnings_list.append(f"Engine failed: {e}")
        logger.warning("Engine simulation failed: %s", e)

    # ── Step 2b: MC uncertainty propagation ────────────────────────────
    if n_mc_samples > 0 and compiled is not None and graph is not None:
        try:
            from sisyphus.physiology.correlated import resample_correlated_abundances

            def graph_sampler(g, rng):
                return resample_correlated_abundances(g, rng).sample(rng)
            if is_infusion:
                from sisyphus.pipeline.uncertainty import propagate_regimen

                mc = propagate_regimen(
                    compiled, graph, drug, regimen, n_samples=n_mc_samples,
                    t_min_h=t_min_h, observation_node=_resolve_observation_node(drug),
                    t_total_h=PRIMARY_SIMULATION_HORIZON_H,
                    graph_sampler=graph_sampler,
                )
            else:
                mc = UncertaintyEngine().propagate_fast(
                    compiled, graph, drug, n_samples=n_mc_samples, t_min_h=t_min_h,
                    graph_sampler=graph_sampler,
                )
            if mc.n_samples > 0:
                parameter_cmax_90ci = mc.cmax_90ci
                logger.info(
                    "MC propagation: %d samples, Cmax 90%% PI = (%.4f, %.4f)",
                    mc.n_samples, parameter_cmax_90ci[0], parameter_cmax_90ci[1],
                )
        except Exception as e:
            if strict:
                raise
            warnings_list.append(f"MC propagation failed: {e}")
            logger.warning("MC propagation failed: %s", e)

    # MC recomputes Cmax independently of engine_pk, so apply the same measured-F
    # exposure-scaling to the PI to keep it consistent with the corrected point.
    if parameter_cmax_90ci is not None and f_correction_k is not None:
        parameter_cmax_90ci = (
            parameter_cmax_90ci[0] * f_correction_k,
            parameter_cmax_90ci[1] * f_correction_k,
        )

    return (engine_pk, graph, compiled, drug, sim_result, observation_node,
            phenotype_applied, phenotype_unsupported, f_correction_k,
            engine_f_value, parameter_cmax_90ci), warnings_list


def _run_ml_track(smiles, dose_mg, route, strict):
    """Return the track prediction and warnings."""
    warnings_list: list[str] = []
    ml_pk: PKEndpoints | None = None
    if route == Route.ORAL:
        try:
            from sisyphus.ml.models import PKPredictor
            predictor = PKPredictor()
            ml_cmax = predictor.predict_cmax(smiles, dose_mg)
            ml_pk = PKEndpoints(
                cmax=ml_cmax,
                tmax=None,
                auc_0t=None,
            )
            logger.info("ML PK: Cmax=%.4f mg/L", ml_cmax.mean)
        except Exception as e:
            if strict:
                raise
            warnings_list.append(f"ML prediction failed: {e}")
            logger.warning("ML prediction failed: %s", e)

    return ml_pk, warnings_list


def _run_clf_track(smiles, dose_mg, route, strict, engine_pk, adme):
    """Return the track prediction and warnings."""
    warnings_list: list[str] = []
    clf_pk: PKEndpoints | None = None
    if route == Route.ORAL:
        try:
            from sisyphus.ml.clf_predictor import CLFPredictor
            clf_pred = CLFPredictor()
            engine_tmax = engine_pk.tmax.mean if engine_pk is not None else None
            peff_val = adme.peff.mean if adme is not None else None
            clf_cmax, ka_method = clf_pred.predict_cmax(
                smiles, dose_mg, engine_tmax=engine_tmax, peff=peff_val,
            )
            clf_pk = PKEndpoints(
                cmax=clf_cmax,
                tmax=None,
                auc_0t=None,
            )
            logger.info("CL/F PK: Cmax=%.4f mg/L (ka=%s)", clf_cmax.mean, ka_method)
        except Exception as e:
            if strict:
                raise
            warnings_list.append(f"CL/F prediction failed: {e}")
            logger.warning("CL/F prediction failed: %s", e)

    return clf_pk, warnings_list


def _run_vdss_track(dose_mg, route, strict, adme):
    """Return the track prediction and warnings."""
    warnings_list: list[str] = []
    _BW_KG_VDSS = 70.0
    vdss_cmax_val: float | None = None
    if route == Route.ORAL:
        try:
            vdss_cmax_val = dose_mg / (adme.vdss.mean * _BW_KG_VDSS)
            logger.info("VDss analytical: Cmax=%.4f mg/L (VDss=%.2f L/kg)",
                        vdss_cmax_val, adme.vdss.mean)
        except Exception as e:
            if strict:
                raise
            warnings_list.append(f"VDss analytical failed: {e}")
            logger.warning("VDss analytical failed: %s", e)

    return vdss_cmax_val, warnings_list


def _blend_tracks(engine_pk, ml_pk, clf_pk, vdss_cmax_val, dose_mg, profile, adme):
    """Combine Cmax tracks and copy other endpoints from their source track."""
    from sisyphus.ml.ensemble import MetaLearner

    # ── Step 4: Meta-learner ─────────────────────────────────────────────
    meta = MetaLearner()
    cmax_prediction = meta.combine_cmax(
        engine_pk,
        ml_pk,
        dose_mg=dose_mg,
        logp=profile.logp,
        tpsa=profile.tpsa,
        mw=profile.mw,
        fup=adme.fup.mean,
        clint=adme.clint.mean,
        compound_type=profile.compound_type,
        pgp_flag="PGP_EFFLUX_RISK" in profile.ad_flags,
        clf_pk=clf_pk,
        vdss_cmax=vdss_cmax_val,
    )

    # Backwards-compatible endpoint bundle. Only Cmax is a meta prediction;
    # every other populated endpoint is copied from a named source track.
    endpoint_source = engine_pk or ml_pk
    final_pk = PKEndpoints(
        cmax=cmax_prediction.cmax,
        tmax=endpoint_source.tmax if endpoint_source else None,
        auc_0t=endpoint_source.auc_0t if endpoint_source else None,
        auc_0inf=endpoint_source.auc_0inf if endpoint_source else None,
        t_half=endpoint_source.t_half if endpoint_source else None,
        cl=endpoint_source.cl if endpoint_source else None,
        vss=endpoint_source.vss if endpoint_source else None,
    )

    # ── Determine method ─────────────────────────────────────────────────
    available_track_names = tuple(name for name, _ in cmax_prediction.tracks)
    if len(available_track_names) >= 2:
        method = "hybrid"
    elif available_track_names:
        method = available_track_names[0]
    else:
        method = "none"

    return (cmax_prediction, final_pk, available_track_names, method), []


def _applicability_flags(profile, drug):
    """Evaluate structural applicability flags and return their warnings."""
    # ── P7: acid-low-fup flag (ketorolac-class) ──────────────────────────
    # Highly protein-bound acids (pKa<5, DrugBank measured fup<0.02) are a
    # documented engine structural limitation — 2026-04-11 fup-override
    # attempt regressed engine AAFE by 0.306 across 107-holdout. Flag
    # informationally only. Uses DrugBank measured fup (not XGBoost-predicted)
    # because the XGBoost model systematically overpredicts fup on this class.
    extra_flags = list(profile.ad_flags)
    pka_val = getattr(profile, "pka", None)
    if pka_val is not None and pka_val < 5.0:
        try:
            from sisyphus.predict.drugbank import drugbank_lookup
            _db_fup = drugbank_lookup().get_fup(profile.smiles)
        except Exception:
            _db_fup = None
        if (_db_fup is not None and _db_fup < 0.02
                and "HIGH_ACID_LOW_FUP" not in extra_flags):
            extra_flags.append("HIGH_ACID_LOW_FUP")
    if drug is not None:
        in_ad, prodrug_warnings = _adjust_ad_for_prodrug(drug, extra_flags)
    else:
        in_ad, prodrug_warnings = len(extra_flags) == 0, []


    return extra_flags, in_ad, prodrug_warnings


def _attach_intervals(
    cmax_prediction, final_pk, parameter_cmax_90ci, route, measured_adme,
    phenotypes, kp_method,
):
    """Attach development residual and parameter intervals to the Cmax result."""
    # ── Distinct residual and parameter intervals ────────────────────────
    # The residual band is empirical development evidence, not valid split
    # conformal calibration: one component model saw part of the calibration
    # corpus during fitting. It applies only to the unchanged, SMILES-only oral
    # path with all four tracks and the default Kp method. Parameter MC is
    # retained separately and is never overwritten.
    _q90 = _development_residual_q90_meta()
    residual_cmax_90ci: tuple[float, float] | None = None
    residual_applicable = (
        route == Route.ORAL
        and _RESOURCES.profile == "public"
        and measured_adme is None
        and not phenotypes
        and kp_method == "rodgers_rowland"
        and {name for name, _ in cmax_prediction.tracks} == {"engine", "ml", "clf", "vdss"}
        and _q90 is not None
        and final_pk.cmax.mean > 0
    )
    if residual_applicable:
        _factor = 10.0 ** _q90
        residual_cmax_90ci = (
            final_pk.cmax.mean / _factor,
            final_pk.cmax.mean * _factor,
        )
    primary_interval = residual_cmax_90ci or parameter_cmax_90ci
    primary_interval_source = (
        "development_empirical_residual"
        if residual_cmax_90ci is not None
        else "parameter_monte_carlo" if parameter_cmax_90ci is not None else None
    )
    cmax_prediction = replace(
        cmax_prediction,
        interval_90=primary_interval,
        interval_source=primary_interval_source,
        residual_interval_90=residual_cmax_90ci,
        residual_interval_source=(
            "development_empirical_residual" if residual_cmax_90ci is not None else None
        ),
        parameter_interval_90=parameter_cmax_90ci,
        parameter_interval_source=(
            "parameter_monte_carlo" if parameter_cmax_90ci is not None else None
        ),
    )

    return cmax_prediction, []


def predict(
    smiles: str,
    dose_mg: float,
    route: str = "oral",
    n_mc_samples: int = 0,
    infusion_duration_min: float | None = None,
    *,
    phenotypes: dict[str, str] | None = None,
    phenotype_scale_overrides: dict[str, float] | None = None,
    kp_method: str = "rodgers_rowland",
    measured_adme: MeasuredADMEInput | None = None,
    compute_f_engine: bool = False,
    strict: bool = False,
    measured_iv: tuple[HumanIVMeasurement, ...] | None = None,
) -> PredictionResult:
    """End-to-end prediction: SMILES -> PredictionResult.

    Pipeline:
    1. predict layer: SMILES -> MolecularProfile -> ADMEProperties -> DrugOnGraph
    2. engine layer: DrugOnGraph + BodyGraph -> SimResult (with MC)
    3. pk layer: SimResult -> PKEndpoints
    4. ml layer: SMILES -> direct PKEndpoints
    5. meta-learner: combine engine + ML -> final PKEndpoints

    Args:
        smiles: Input SMILES string.
        dose_mg: Dose in mg.
        route: Administration route (``"oral"`` or ``"iv"``).
        n_mc_samples: Number of Monte Carlo samples for uncertainty
            propagation.  When > 0, runs MC and computes 90% PI
            for Cmax.  0 (default) skips MC for speed.
        infusion_duration_min: IV infusion duration in minutes. Only valid
            for route='iv'. When > 0.5, routes the deterministic simulation
            through ``regimen.solver`` (zero-order input) instead of the
            bolus y0 shortcut. ``None`` or <= 0.5 falls back to V3 bolus.
            MC uses the same regimen solver for every sampled parameter set.
        phenotypes: Optional CPIC phenotype assignments mapping enzyme or
            transporter gene tag (e.g., ``"CYP2D6"``, ``"SLCO1B1"``) to
            phenotype label (``"PM"``/``"IM"``/``"EM"``/``"NM"``/``"UM"``/
            ``"RM"``). When provided, the body graph's enzyme and
            transporter abundances at the liver node are scaled by the
            corresponding CPIC activity multipliers before simulation.
            Liver-sourced enzyme abundances passed to IVIVE inherit the
            scaling, so CLint and downstream PK endpoints are
            phenotype-conditional. ``None`` (default) is the
            average-patient prediction. See
            ``sisyphus.predict.phenotype.PHENOTYPE_SCALES``.
        phenotype_scale_overrides: Optional ``{gene: effective_scale}`` dict
            forwarded to ``apply_phenotype_to_graph``. When provided and a
            gene matches a key in ``phenotypes``, the override replaces the
            CPIC default scale for that gene. Values are caller-supplied
            and caller-justified — Sisyphus does not endorse specific values.
        kp_method: Tissue partition coefficient (Kp) calculation method.
            One of ``"rodgers_rowland"`` (full R&R default),
            ``"rodgers_rowland_approx"`` (former approximation),
            ``"poulin_theil"``, ``"berezhkovskiy"`` (modified Poulin),
            or ``"provided"``
            (use values supplied via ``measured_adme.kp_overrides``).
            Forwarded to ``build_drug_on_graph``; the prior
            implementation hard-coded the default and made the per-drug
            field unreachable through the public API (hardening backlog
            B3, 2026-05-02).
        measured_adme: Optional measured ADME values, tissue Kp values, and
            enzyme Km values. Kp and Km maps use ``Distribution`` values.
        measured_iv: Reviewed human IV VDss and CL pairs for the same oral parent.
            Selects a conditional Cmax point and preserves the original Meta comparison.
        compute_f_engine: when True (and route='oral'), run the engine's
            IV-reference solve and surface the emergent oral bioavailability
            on ``PredictionResult.engine_f`` (converged AUC_oral/AUC_iv).
            Default False keeps the SMILES-only path bit-identical (no extra
            solve, ``engine_f`` is None). Used by the engine-as-prior MIPD F
            latent so callers need not re-derive F_engine via a probe call.
        strict: Fail on unavailable engine/ML/analytical tracks and unsupported
            phenotype inputs instead of returning a fallback result. Intended for CI,
            benchmark generation, and audited deployments.

    Returns:
        PredictionResult with combined PK endpoints and uncertainty.

    Raises:
        ValueError: If the SMILES string is invalid, or if
            ``infusion_duration_min`` is set for a non-IV route, or if
            ``infusion_duration_min`` is negative.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("smiles must be a non-empty string")
    if isinstance(dose_mg, bool) or not isinstance(dose_mg, numbers.Real):
        raise ValueError("dose_mg must be a positive finite number")
    dose_mg = float(dose_mg)
    if not math.isfinite(dose_mg) or dose_mg <= 0:
        raise ValueError(f"dose_mg must be positive and finite, got {dose_mg!r}")
    if route not in {Route.ORAL, Route.IV}:
        raise ValueError(f"route must be 'oral' or 'iv', got {route!r}")
    if isinstance(route, Route):
        route = route.value
    if kp_method not in {
        "rodgers_rowland", "rodgers_rowland_approx", "poulin_theil", "berezhkovskiy",
        "provided",
    }:
        raise ValueError(f"Unknown kp_method {kp_method!r}")
    if kp_method == "provided" and not (measured_adme and measured_adme.kp_overrides):
        raise ValueError("kp_method='provided' requires measured_adme.kp_overrides")
    if isinstance(n_mc_samples, bool) or not isinstance(n_mc_samples, int) or n_mc_samples < 0:
        raise ValueError("n_mc_samples must be a non-negative integer")
    if infusion_duration_min is not None:
        if not isinstance(infusion_duration_min, numbers.Real) or not math.isfinite(
            float(infusion_duration_min)
        ):
            raise ValueError("infusion_duration_min must be finite")
        infusion_duration_min = float(infusion_duration_min)
        if route != Route.IV:
            raise ValueError(
                f"infusion_duration_min={infusion_duration_min!r} requires "
                f"route='iv', got route={route!r}"
            )
        if infusion_duration_min < 0:
            raise ValueError(
                f"infusion_duration_min must be non-negative, "
                f"got {infusion_duration_min}"
            )
        if infusion_duration_min >= 24 * 60 - 5:
            raise ValueError("infusion_duration_min leaves no post-infusion observation in 24h")
    iv_prediction = None
    if measured_iv is not None:
        from sisyphus.ml.measured_iv import predict_measured_iv

        if (
            route != Route.ORAL or phenotypes or phenotype_scale_overrides
            or measured_adme is not None or kp_method != "rodgers_rowland"
        ):
            raise ValueError("Measured IV Cmax requires an oral prediction with default physiology")
        measured_iv = tuple(measured_iv)
        iv_prediction = predict_measured_iv(smiles, dose_mg, measured_iv)

    # Import sub-layers here to avoid circular imports and to register flux specs.
    import sisyphus.engine.flux  # noqa: F401 -- register flux specs
    from sisyphus.predict.adme import predict_adme
    from sisyphus.predict.chemistry import compute_profile

    warnings_list: list[str] = []
    # ── Step 1: Chemistry + ADME ─────────────────────────────────────────
    profile = compute_profile(smiles)
    adme = predict_adme(profile)

    # ── Step 1b: measured-ADME override (additive; no-op when None) ──────
    # predict_adme() always runs first, so the ML/VDss tracks never see None.
    # When measured_adme is supplied, REBIND the `adme` name via
    # dataclasses.replace so BOTH build_drug_on_graph calls (this step's and the
    # phenotype back-solve at the liver_enzymes_pre path) consume the substituted
    # values. When None, this block is skipped and `adme` is the unmodified
    # predicted object — the SMILES-only path is bit-identical. Reported
    # measured-input results read result.engine_pk (peff/vdss overrides also move
    # the CLF/VDss meta-tracks; only the engine track is clean).
    if measured_adme is not None:
        from dataclasses import replace as _dc_replace
        _ov: dict[str, Distribution] = {}
        if measured_adme.fup is not None:
            _ov["fup"] = Distribution(mean=measured_adme.fup, cv=measured_adme.fup_cv)
        if measured_adme.clint is not None:
            _ov["clint"] = Distribution(mean=measured_adme.clint, cv=measured_adme.clint_cv)
        if measured_adme.peff is not None:
            _ov["peff"] = Distribution(mean=measured_adme.peff, cv=measured_adme.peff_cv)
        if measured_adme.vdss is not None:
            _ov["vdss"] = Distribution(mean=measured_adme.vdss, cv=measured_adme.vdss_cv)
        if measured_adme.rbp is not None:
            _ov["rbp"] = Distribution(mean=measured_adme.rbp, cv=measured_adme.rbp_cv)
        if measured_adme.solubility is not None:
            _ov["solubility"] = Distribution(
                mean=measured_adme.solubility, cv=measured_adme.solubility_cv
            )
        if _ov:
            adme = _dc_replace(adme, **_ov)
            warnings_list.append(f"measured_adme:overrides={sorted(_ov)}")
        # measured-F is oral-only (F=1 by definition for IV); warn + ignore else.
        if measured_adme.f_bioavail is not None and route != Route.ORAL:
            warnings_list.append(
                "measured_adme:f_bioavail ignored for non-oral route (F=1 for IV)"
            )

    # ── DrugBank enrichment tags ──────────────────────────────────────
    # NOTE: fup tag checks data availability + sanity range but does NOT
    # replicate the 5x cross-validation guard from adme.py.  This means
    # a drug whose DrugBank fup was rejected by the 5x guard will still
    # be tagged as "drugbank:fup" (~5-10% of cases).  This is an accepted
    # imprecision per spec §5.5 — gold group has minor silver contamination.
    has_cyp_fm_annotation = False
    try:
        from sisyphus.predict.drugbank import drugbank_lookup
        from sisyphus.predict.ivive import _DEFAULT_FM
        db = drugbank_lookup()
        canonical = profile.smiles
        substrate_enzymes = db.get_substrate_enzymes(canonical)
        has_cyp_fm_annotation = bool(substrate_enzymes and substrate_enzymes & _DEFAULT_FM.keys())
        if has_cyp_fm_annotation:
            warnings_list.append("drugbank:enzyme_fm")
        db_fup = db.get_fup(canonical)
        if db_fup is not None and 0.001 <= db_fup <= 1.0:
            warnings_list.append("drugbank:fup")
        if db.get_pka(canonical) is not None:
            warnings_list.append("drugbank:pka")
        if db.get_logp(canonical) is not None:
            warnings_list.append("drugbank:logp")
    except Exception:
        pass  # DrugBank tagging is advisory, never blocks pipeline
    (engine_pk, graph, compiled, drug, sim_result, observation_node,
     phenotype_applied, phenotype_unsupported, f_correction_k,
     engine_f_value, parameter_cmax_90ci), track_warnings = _run_engine_track(
        smiles, dose_mg, route, phenotypes, phenotype_scale_overrides, kp_method,
        profile, adme, measured_adme, compute_f_engine, strict, n_mc_samples,
        infusion_duration_min,
    )
    warnings_list.extend(track_warnings)
    if (not has_cyp_fm_annotation and phenotypes
            and any(tag.startswith("CYP") for tag in phenotypes)
            and "fm:validation:pgx_fm_registry" not in track_warnings):
        warnings_list.append("fm:compound-type default; phenotype effect is class-generic")

    ml_pk, track_warnings = _run_ml_track(smiles, dose_mg, route, strict)
    warnings_list.extend(track_warnings)
    clf_pk, track_warnings = _run_clf_track(
        smiles, dose_mg, route, strict, engine_pk, adme
    )
    warnings_list.extend(track_warnings)
    vdss_cmax_val, track_warnings = _run_vdss_track(dose_mg, route, strict, adme)
    warnings_list.extend(track_warnings)

    (cmax_prediction, final_pk, available_track_names, method), blend_warnings = _blend_tracks(
        engine_pk, ml_pk, clf_pk, vdss_cmax_val, dose_mg, profile, adme
    )
    warnings_list.extend(blend_warnings)

    extra_flags, in_ad, flag_warnings = _applicability_flags(profile, drug)
    warnings_list.extend(flag_warnings)

    cmax_prediction, interval_warnings = _attach_intervals(
        cmax_prediction, final_pk, parameter_cmax_90ci, route, measured_adme,
        phenotypes, kp_method,
    )
    warnings_list.extend(interval_warnings)

    # ── Applicability (legacy confidence adapter) ─────────────────────────
    # AD membership has not demonstrated empirical error stratification, so
    # never emit "high confidence".  Keep the legacy field for clients while
    # exposing the underlying structural flags separately.
    if not in_ad:
        confidence = "low"
    else:
        confidence = "medium"
    if sim_result is not None and sim_result.mass_balance_error > 1e-4:
        warnings_list.append(
            f"Mass balance error exceeds 1e-4: {sim_result.mass_balance_error:.3g}"
        )
        confidence = "low"

    engine_simulation = None
    if (
        engine_pk is not None
        and sim_result is not None
        and observation_node is not None
        and observation_node in sim_result.concentrations
    ):
        engine_simulation = EngineSimulation(
            endpoints=engine_pk,
            observation_node=observation_node,
            time_h=tuple(float(v) for v in sim_result.time_h),
            concentration_mg_l=tuple(
                float(v) * (f_correction_k if f_correction_k is not None else 1.0)
                for v in sim_result.concentrations[observation_node]
            ),
            solver_success=bool(sim_result.solver_success),
            mass_balance_error=float(sim_result.mass_balance_error),
        )

    if not available_track_names:
        execution_status = "failed"
    elif engine_pk is None:
        execution_status = "degraded_missing_engine"
    elif route == Route.ORAL and ml_pk is None:
        execution_status = "degraded_missing_ml"
    elif phenotype_unsupported:
        execution_status = "partial_unsupported_input"
    else:
        execution_status = "ok"

    meta_comparison = None
    if iv_prediction is not None:
        meta_comparison = cmax_prediction
        cmax_prediction = iv_prediction
        method = iv_prediction.method
        final_pk = replace(final_pk, cmax=iv_prediction.cmax)

    return PredictionResult(
        drug_name=profile.smiles[:30],
        smiles=profile.smiles,
        dose_mg=dose_mg,
        route=route,
        pk=final_pk,
        method=method,
        engine_pk=engine_pk,
        ml_pk=ml_pk,
        clf_pk=clf_pk,
        confidence=confidence,
        in_applicability_domain=in_ad,
        ad_flags=tuple(extra_flags),
        warnings=tuple(warnings_list),
        cmax_90ci=cmax_prediction.interval_90,
        phenotypes_applied=phenotype_applied,
        engine_f=engine_f_value,
        cmax_prediction=cmax_prediction,
        meta_comparison=meta_comparison,
        measured_iv=measured_iv or (),
        engine_simulation=engine_simulation,
        phenotypes_requested=tuple(phenotypes.items()) if phenotypes else (),
        phenotypes_unsupported=phenotype_unsupported,
        execution_status=execution_status,
        resource_profile=_RESOURCES.profile,
        artifact_provenance=artifact_provenance(_RESOURCES.profile, measured_iv=bool(measured_iv)),
    )
