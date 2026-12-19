"""Pipeline orchestration: crawl -> clean -> extract -> validate.

Each domain is processed independently inside a guard, so a failure on
one site produces a low-confidence record with the error attached
instead of crashing the run (Step 4: Fallback & Resilience).
"""

from __future__ import annotations

import hashlib
import logging

from .crawler import Crawler
from .extractor import (
    confidence_score,
    find_emails,
    find_leadership,
    find_linkedin_urls,
    guess_icp,
    html_to_clean_text,
)
from .llm import LLMExtractor, search_linkedin_via_tavily
from .models import CompanyIntel, TeamMember, Usage

log = logging.getLogger(__name__)
MAX_LLM_CHARS = 12000  # token budget per domain across all pages


def _heuristic_fields(domain: str, pages: list[dict]) -> dict:
    """Deterministic extraction used when no LLM is available."""
    all_text = "\n".join(p["text"] for p in pages)
    all_links = [link for p in pages for link in p["links"]]
    linkedin_urls = find_linkedin_urls(all_text, all_links)

    overview = ""
    for page in pages:
        if page["meta_description"]:
            overview = page["meta_description"]
            break
    if not overview and pages:
        # First substantive lines of the homepage as a summary seed.
        lines = [ln for ln in pages[0]["text"].split("\n") if len(ln) > 40]
        overview = " ".join(lines[:2])[:300]

    # Leadership only from about/team/company pages: customer-story and
    # pricing pages name other companies' executives, which would
    # pollute the record with false positives.
    leadership_pages = [
        p for p in pages
        if any(h in p["url"].lower()
               for h in ("about", "team", "leadership", "company"))
    ] or pages[:1]
    leadership_text = "\n".join(p["text"] for p in leadership_pages)

    return {
        "company_overview": overview.strip(),
        "target_audience_icp": guess_icp(all_text),
        "contact_points": find_emails(all_text, domain),
        "key_leadership": find_leadership(leadership_text, linkedin_urls),
    }


def _merge(llm_fields: dict, heuristic: dict) -> dict:
    """LLM output wins; heuristics fill any gaps it left empty."""
    merged = dict(heuristic)
    for key, value in llm_fields.items():
        if value:
            merged[key] = value
    # Emails/LinkedIn found deterministically are ground truth; union them.
    emails = list(dict.fromkeys(
        (llm_fields.get("contact_points") or []) + heuristic["contact_points"]
    ))
    merged["contact_points"] = emails[:10]
    return merged


def enrich_domain(domain: str, crawler: Crawler, llm: LLMExtractor) -> CompanyIntel:
    record = CompanyIntel(domain=domain)
    try:
        crawl = crawler.crawl(domain)
        record.domain = crawl["domain"]
        record.errors.extend(crawl["errors"])
        record.pages_fetched = [p["url"] for p in crawl["pages"]]

        cleaned_pages = []
        seen_hashes: set[str] = set()
        for page in crawl["pages"]:
            cleaned = html_to_clean_text(page["html"])
            # Redirect aliases (/about -> /company/about-postman) return
            # identical content; keep each unique page once so token
            # budget and pages_fetched stay honest.
            digest = hashlib.sha256(cleaned["text"][:2000].encode()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            cleaned["url"] = page["url"]
            cleaned_pages.append(cleaned)
        record.pages_fetched = [p["url"] for p in cleaned_pages]

        if not cleaned_pages:
            record.errors.append("no pages could be fetched")
            return record

        heuristic = _heuristic_fields(record.domain, cleaned_pages)

        combined_text = "\n\n".join(
            f"## {p['url']}\n{p['meta_description']}\n{p['text']}"
            for p in cleaned_pages
        )[:MAX_LLM_CHARS]

        fields, usage, llm_error = llm.extract(record.domain, combined_text)
        if fields:
            merged = _merge(fields, heuristic)
            record.extraction_method = f"llm:{llm.model}+heuristic-merge"
            record.usage = Usage(**usage) if usage else Usage(model=llm.model)
            llm_confidence = fields.get("data_confidence_score")
        else:
            merged = heuristic
            record.extraction_method = "heuristic-fallback"
            if llm_error and llm.configured:
                record.errors.append(llm_error)
            llm_confidence = None

        overview = str(merged.get("company_overview", "")).strip()
        # Brief asks for a concise 2-sentence summary; enforce it.
        sentences = [s.strip() for s in overview.replace("\n", " ").split(". ") if s.strip()]
        record.company_overview = ". ".join(sentences[:2])
        if record.company_overview and not record.company_overview.endswith("."):
            record.company_overview += "."
        record.target_audience_icp = str(
            merged.get("target_audience_icp", "")
        ).strip()
        record.contact_points = list(merged.get("contact_points", []))
        record.key_leadership = [
            TeamMember(
                name=str(m.get("name", "")).strip(),
                role=str(m.get("role", "")).strip(),
                linkedin_url=str(m.get("linkedin_url", "")).strip(),
            )
            for m in merged.get("key_leadership", [])
            if isinstance(m, dict) and m.get("name")
        ]

        # Bonus: external search for missing founder LinkedIn URLs.
        for member in record.key_leadership:
            if not member.linkedin_url:
                member.linkedin_url = search_linkedin_via_tavily(
                    record.domain, member.name
                )

        heuristic_confidence = confidence_score(
            merged, pages_fetched=len(record.pages_fetched)
        )
        record.data_confidence_score = (
            round((float(llm_confidence) + heuristic_confidence) / 2, 2)
            if isinstance(llm_confidence, (int, float))
            else heuristic_confidence
        )
        log.info(
            "%s -> %d pages, confidence %.2f, method %s",
            record.domain,
            len(record.pages_fetched),
            record.data_confidence_score,
            record.extraction_method,
        )
    except Exception as exc:  # last-resort guard: never crash the run
        record.errors.append(f"unexpected failure: {exc.__class__.__name__}: {exc}")
        log.exception("enrichment failed for %s", domain)
    return record


def enrich_domains(
    domains: list[str], use_playwright: bool = False
) -> list[CompanyIntel]:
    if not use_playwright:
        # Auto-enable headless rendering when Playwright is installed,
        # so JS-heavy pages work without an extra flag.
        try:
            import playwright  # noqa: F401

            use_playwright = True
        except ImportError:
            use_playwright = False
    crawler = Crawler(use_playwright=use_playwright)
    llm = LLMExtractor()
    if not llm.configured:
        log.warning(
            "No LLM API key configured; using deterministic fallback "
            "extractor. Set LLM_API_KEY in .env for LLM extraction."
        )
    return [enrich_domain(domain, crawler, llm) for domain in domains]
