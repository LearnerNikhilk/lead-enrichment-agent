"""Unit tests for the deterministic extraction layer (no network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lead_enrichment_agent.extractor import (
    confidence_score,
    find_emails,
    find_leadership,
    html_to_clean_text,
)

SAMPLE_HTML = """
<html><head><title>Acme</title>
<meta name="description" content="Acme builds developer APIs.">
<style>.x{color:red}</style><script>alert(1)</script></head>
<body><nav>Home Pricing</nav>
<h1>Build backend applications faster</h1>
<p>Contact us at sales@acme.com or support@acme.com</p>
<div>Jane Doe</div><div>Co-founder &amp; CEO</div>
<a href="https://www.linkedin.com/in/jane-doe">LinkedIn</a>
<a href="/about">About</a>
</body></html>
"""


def test_html_cleaning_strips_scripts_and_styles():
    page = html_to_clean_text(SAMPLE_HTML)
    assert page["title"] == "Acme"
    assert page["meta_description"] == "Acme builds developer APIs."
    assert "alert" not in page["text"]
    assert "color:red" not in page["text"]
    assert "/about" in page["links"]


def test_find_emails_prefers_generic_on_domain():
    emails = find_emails("sales@acme.com support@acme.com a@other.com", "acme.com")
    assert emails[0] in ("sales@acme.com", "support@acme.com")
    assert "a@other.com" not in emails


def test_find_leadership_adjacent_name_and_role():
    text = "Jane Doe\nCo-founder & CEO\nJohn Smith, CTO"
    members = find_leadership(text, ["https://www.linkedin.com/in/jane-doe"])
    names = {m["name"] for m in members}
    assert "Jane Doe" in names
    jane = next(m for m in members if m["name"] == "Jane Doe")
    assert jane["linkedin_url"].endswith("jane-doe")


def test_confidence_score_bounds():
    full = {
        "company_overview": "x",
        "target_audience_icp": "y",
        "contact_points": ["a@b.com"],
        "key_leadership": [
            {"name": "Jane Doe", "linkedin_url": "https://linkedin.com/in/jane"}
        ],
    }
    assert confidence_score(full, pages_fetched=5) == 1.0
    assert confidence_score({}, pages_fetched=0) == 0.0
    # Leadership without a LinkedIn URL cannot reach full marks.
    no_linkedin = dict(full, key_leadership=[{"name": "Jane Doe"}])
    assert confidence_score(no_linkedin, pages_fetched=5) == 0.9


def test_validate_extraction_schema():
    from lead_enrichment_agent.models import validate_extraction

    ok = validate_extraction(
        {
            "company_overview": "Acme builds APIs. For developers.",
            "target_audience_icp": "Developers",
            "contact_points": ["sales@acme.com"],
            "key_leadership": [{"name": "Jane Doe", "role": "CEO"}],
            "data_confidence_score": 1.7,  # must clamp to 1.0
            "unexpected_field": "ignored",
        }
    )
    assert ok["data_confidence_score"] == 1.0
    assert ok["key_leadership"][0]["name"] == "Jane Doe"
    assert validate_extraction("not a dict") == {}
