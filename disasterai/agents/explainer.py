"""Stage 3 Explainer: Gemini 2.5 Flash grounded rationale with deterministic fallback."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from disasterai.agents.assessor import load_agent_config
from disasterai.schemas import ZoneAssessment, ZoneRecommendation

logger = logging.getLogger(__name__)


def _template_rationale(
    zone: ZoneAssessment,
    metrics: dict[str, Any],
    rec: ZoneRecommendation,
) -> str:
    """Deterministic 2-3 sentence fallback rationale citing only computed JSON numbers."""
    access_mode = metrics.get("access_mode", "boat_or_air")
    people = int(metrics.get("people_detected", zone.detected_people))
    pop_risk = int(metrics.get("population_at_risk", zone.affected_population))
    flood_pct = round(float(metrics.get("flood_fraction", zone.flood_coverage_pct / 100.0)) * 100.0, 1)
    vuln_fac = int(metrics.get("vulnerable_facilities", len(zone.critical_facilities)))
    alloc = rec.allocated_resources
    alloc_str = (
        ", ".join(f"{k}: {v}" for k, v in alloc.items())
        if alloc
        else "no remaining units"
    )

    return (
        f"Priority rank {rec.priority_rank} ({rec.urgency}) for {zone.zone_id} "
        f"(score {zone.priority_score}): {people} detected person(s), {pop_risk} population at risk, "
        f"{flood_pct}% flood coverage, and {vuln_fac} nearby critical facility/facilities. "
        f"For NDMA/TNSDMA/NDRF response via {access_mode}, deploy {alloc_str}."
    )


def _call_gemini_explainer(
    zone: ZoneAssessment,
    metrics: dict[str, Any],
    rec: ZoneRecommendation,
    *,
    model_name: str,
    genai_client: Any | None = None,
) -> str | None:
    """Call google-genai `gemini-3.8-flash` if a client or GEMINI_API_KEY is available."""
    try:
        client = genai_client
        if client is None:
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                return None
            from google import genai
            client = genai.Client(api_key=api_key)

        payload = {
            "zone_id": zone.zone_id,
            "priority_rank": rec.priority_rank,
            "priority_score": zone.priority_score,
            "urgency": rec.urgency,
            "people_detected": metrics.get("people_detected", zone.detected_people),
            "population_at_risk": metrics.get("population_at_risk", zone.affected_population),
            "flood_fraction": metrics.get("flood_fraction", round(zone.flood_coverage_pct / 100.0, 4)),
            "vulnerable_facilities": metrics.get("vulnerable_facilities", len(zone.critical_facilities)),
            "reachable_by_road": metrics.get("reachable_by_road", False),
            "access_mode": metrics.get("access_mode", "boat_or_air"),
            "allocated_resources": rec.allocated_resources,
            "estimated_eta_minutes": rec.estimated_eta_minutes,
            "gnss_constellation": metrics.get("gnss_constellation"),
        }

        prompt = (
            "You are an Indian disaster response coordinator advising NDMA, TNSDMA, and NDRF teams. "
            "Write a concise 2 to 3 sentence justification for the zone below. "
            "STRICT RULE: Cite ONLY numbers that appear verbatim in the JSON below; do not invent or "
            "calculate any new numbers.\n\n"
            f"JSON:\n{json.dumps(payload, indent=2)}"
        )

        response = client.models.generate_content(model=model_name, contents=prompt)
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
    except Exception as exc:
        logger.warning("Gemini explainer failed for %s; using template fallback: %s", zone.zone_id, exc)
        return None
    return None


def generate_explanations(
    zones: list[ZoneAssessment],
    zone_metrics: dict[str, dict[str, Any]],
    recommendations: list[ZoneRecommendation],
    *,
    config: dict[str, Any] | None = None,
    genai_client: Any | None = None,
) -> list[ZoneRecommendation]:
    """Attach grounded 2-3 sentence NDMA/TNSDMA/NDRF explanations to each ZoneRecommendation."""
    cfg = config or load_agent_config()
    model_name = str(cfg.get("explainer", {}).get("model", "gemini-3.8-flash"))
    zone_map = {z.zone_id: z for z in zones}

    explained: list[ZoneRecommendation] = []
    for rec in recommendations:
        zone = zone_map[rec.zone_id]
        metrics = zone_metrics.get(rec.zone_id, {})
        rationale = _call_gemini_explainer(
            zone,
            metrics,
            rec,
            model_name=model_name,
            genai_client=genai_client,
        )
        if not rationale:
            rationale = _template_rationale(zone, metrics, rec)
        explained.append(rec.model_copy(update={"rationale": rationale}))
    return explained
