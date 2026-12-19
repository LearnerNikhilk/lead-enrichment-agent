"""Structured output models for the lead enrichment agent.

The schema mirrors the assignment brief exactly. LLM output is validated
against a Pydantic schema (``ExtractionSchema``) before it is merged;
plain dataclasses carry the final record plus provenance (pages fetched,
extraction method, token/cost usage) so a reviewer can audit how it
was produced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TeamMember:
    name: str
    role: str = ""
    linkedin_url: str = ""


@dataclass
class Usage:
    """LLM token / cost accounting for one domain (bonus requirement)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model: str = ""


@dataclass
class CompanyIntel:
    domain: str
    company_overview: str = ""
    target_audience_icp: str = ""
    contact_points: list[str] = field(default_factory=list)
    key_leadership: list[TeamMember] = field(default_factory=list)
    data_confidence_score: float = 0.0
    # --- provenance / resilience metadata (not part of the brief schema) ---
    pages_fetched: list[str] = field(default_factory=list)
    extraction_method: str = "heuristic-fallback"
    errors: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    def clamp_confidence(self) -> None:
        self.data_confidence_score = round(
            max(0.0, min(1.0, self.data_confidence_score)), 2
        )

    def to_dict(self) -> dict:
        self.clamp_confidence()
        return asdict(self)


# --- Pydantic validation of raw LLM output (Step 3: strict schema) ---
try:
    from pydantic import BaseModel, Field, field_validator

    class _TeamMemberSchema(BaseModel):
        name: str
        role: str = ""
        linkedin_url: str = ""

    class ExtractionSchema(BaseModel):
        """Exact field set the LLM must return; extras are ignored."""

        company_overview: str = ""
        target_audience_icp: str = ""
        contact_points: list[str] = Field(default_factory=list)
        key_leadership: list[_TeamMemberSchema] = Field(default_factory=list)
        data_confidence_score: float = 0.0

        @field_validator("data_confidence_score")
        @classmethod
        def _clamp(cls, value: float) -> float:
            return max(0.0, min(1.0, float(value)))

    def validate_extraction(raw: dict) -> dict:
        """Validate/coerce raw LLM JSON; return {} if it does not conform."""
        try:
            return ExtractionSchema(**raw).model_dump()
        except Exception:
            return {}

except ImportError:  # pydantic optional at runtime; manual coercion fallback
    def _safe_confidence(value) -> float:
        try:
            return max(0.0, min(1.0, float(value or 0)))
        except (TypeError, ValueError):
            return 0.0

    def validate_extraction(raw: dict) -> dict:  # type: ignore[misc]
        if not isinstance(raw, dict):
            return {}
        return {
            "company_overview": str(raw.get("company_overview", "")),
            "target_audience_icp": str(raw.get("target_audience_icp", "")),
            "contact_points": [
                str(e) for e in raw.get("contact_points", []) if isinstance(e, str)
            ],
            "key_leadership": [
                m for m in raw.get("key_leadership", []) if isinstance(m, dict)
            ],
            "data_confidence_score": _safe_confidence(
                raw.get("data_confidence_score", 0)
            ),
        }
