"""Structured output models for the lead enrichment agent.

The schema mirrors the assignment brief exactly. Plain dataclasses are used
so the pipeline runs with zero heavy dependencies; when pydantic is
installed the same fields can be validated through ``CompanyIntel``
(see README). Every record carries provenance (pages fetched, extraction
method, token/cost usage) so a reviewer can audit how it was produced.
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
