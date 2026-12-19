"""HTML -> clean text extraction and deterministic field heuristics.

Token optimisation (Step 2 of the brief) lives here: scripts, styles,
SVGs, nav/footer boilerplate are stripped, whitespace is collapsed,
duplicate lines are removed and the result is capped, so an LLM only
ever sees dense, relevant text -- never a raw HTML tree.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LINKEDIN_RE = re.compile(
    r"https?://(?:www\.)?linkedin\.com/(?:in|company)/[A-Za-z0-9\-_%]+/?"
)
SKIP_TAGS = {
    "script", "style", "svg", "noscript", "iframe", "form", "button",
    "nav", "footer", "header",
}
BOILERPLATE_HINTS = ("cookie", "privacy policy", "terms of service", "all rights reserved")


class _TextExtractor(HTMLParser):
    """Collect visible text, title, meta description and links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title = ""
        self.meta_description = ""
        self.lines: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag in SKIP_TAGS:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta" and not self.meta_description and (
            attr.get("name", "").lower() in ("description", "og:description")
            or attr.get("property", "").lower() == "og:description"
        ):
            self.meta_description = attr.get("content", "").strip()
        if tag == "a" and attr.get("href"):
            self.links.append(attr["href"].strip())
        if tag in ("p", "div", "section", "article", "li", "h1", "h2", "h3", "br"):
            self.lines.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._skip_depth:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title += text
            return
        self.lines.append(text)


def html_to_clean_text(html: str, max_chars: int = 6000) -> dict:
    """Return {title, meta_description, text, links} for one page."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:  # malformed HTML should never crash the pipeline
        pass

    seen: set[str] = set()
    clean_lines: list[str] = []
    for raw in " ".join(parser.lines).split("\n"):
        line = re.sub(r"\s+", " ", raw).strip()
        if len(line) < 3:
            continue
        low = line.lower()
        if any(hint in low for hint in BOILERPLATE_HINTS) and len(line) < 80:
            continue
        if low in seen:
            continue
        seen.add(low)
        clean_lines.append(line)

    text = "\n".join(clean_lines)[:max_chars]
    return {
        "title": parser.title.strip(),
        "meta_description": parser.meta_description,
        "text": text,
        "links": parser.links,
    }


def find_emails(text: str, domain: str) -> list[str]:
    """Public/generic emails, preferring addresses on the company domain."""
    found = []
    for email in EMAIL_RE.findall(text):
        email = email.lower().rstrip(".")
        if email.endswith((".png", ".jpg", ".svg", ".gif", ".webp")):
            continue
        if email not in found:
            found.append(email)
    # abuse@ inboxes are for reporting, not lead contact points.
    found = [e for e in found if not e.startswith("abuse@")]
    on_domain = [
        e for e in found
        if e.rsplit("@", 1)[-1] == domain
        or e.rsplit("@", 1)[-1].endswith("." + domain)
    ]
    generic = ("contact@", "sales@", "support@", "hello@", "info@", "team@")
    low_value = ("legal@", "privacy@", "security@", "noreply@", "no-reply@")

    def rank(email: str) -> tuple[int, str]:
        if email.startswith(generic):
            return (0, email)
        if email.startswith(low_value):
            return (2, email)
        return (1, email)

    return sorted(on_domain or found, key=rank)[:10]


def find_linkedin_urls(text: str, links: list[str]) -> list[str]:
    urls: list[str] = []
    for url in LINKEDIN_RE.findall(text) + [
        link for link in links if "linkedin.com/" in link
    ]:
        url = url.rstrip("/")
        if url not in urls:
            urls.append(url)
    return urls[:10]


ROLE_KEYWORDS = (
    "chief executive officer", "ceo", "co-founder", "cofounder", "founder",
    "chief technology officer", "cto", "chief operating officer", "coo",
    "chief product officer", "cpo", "chief marketing officer", "cmo",
    "vp of engineering", "vp engineering", "head of engineering",
    "head of product", "head of marketing", "president", "director",
)
_NAME_RE = re.compile(r"^[A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2}$")


def find_leadership(text: str, linkedin_urls: list[str]) -> list[dict]:
    """Heuristic leadership extraction from cleaned page text.

    Looks for a name-like line adjacent to a role keyword line (the
    layout most /team and /about pages use). Only names actually present
    on the page are returned -- nothing is invented.
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    members: list[dict] = []
    seen: set[str] = set()

    def _add(name: str, role: str) -> None:
        # Drop trailing fragments like "Jakob Steinn Co" from split lines.
        name = re.sub(r"\s+(Co|Inc|Ltd|The)$", "", name.strip())
        if not _NAME_RE.match(name):
            return
        # Reject product/feature phrases that look like names,
        # e.g. "Row Level Security" near a CTO mention.
        stopwords = {
            "row", "level", "security", "data", "cloud", "product",
            "platform", "team", "customer", "developer", "api",
            "open", "source", "real", "time", "machine", "learning",
            "vulnerability", "management", "engineering", "support",
            "sales", "marketing", "compliance", "privacy", "legal",
            "risk", "threat", "incident", "response", "success",
            "growth", "revenue", "operations", "finance", "people",
        }
        if any(part.lower() in stopwords for part in name.split()):
            return
        pretty_role = role.title().replace("Ceo", "CEO").replace("Cto", "CTO")
        pretty_role = pretty_role.replace("Coo", "COO").replace("Cpo", "CPO")
        pretty_role = pretty_role.replace("Cmo", "CMO")
        if name.lower() not in seen and len(members) < 10:
            seen.add(name.lower())
            members.append(
                {"name": name, "role": pretty_role, "linkedin_url": ""}
            )

    # Prose mentions: "Abhinav Asthana, Postman's CEO and co-founder, ..."
    for match in re.finditer(
        r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b[^.\n]{0,60}?"
        r"\b(CEO|CTO|COO|CPO|CMO|co-founder|cofounder)\b",
        text,
    ):
        _add(match.group(1), match.group(2))

    for i, line in enumerate(lines):
        low = line.lower()
        matched_role = next((r for r in ROLE_KEYWORDS if r in low), None)
        if not matched_role:
            continue
        # Investor/advisor lists label people by their OTHER company:
        # "PagerDuty Cofounder", "GitHub CTO", "1Password CTO, Ex-Facebook".
        if re.match(
            r"^[A-Z0-9][A-Za-z0-9.]+\s+"
            r"(Co-?founder|Founder|CEO|CTO|COO|CPO|CMO)$",
            line,
        ) or "ex-" in low:
            continue
        # "Name, CEO" / "Name - Co-founder" on one line
        parts = re.split(r"[,|–—-]", line)
        if len(parts) > 1 and _NAME_RE.match(parts[0].strip()):
            _add(parts[0].strip(), matched_role)
            continue
        # Name on the previous or next line
        for j in (i - 1, i + 1):
            if 0 <= j < len(lines) and _NAME_RE.match(lines[j]):
                _add(lines[j], matched_role)
                break

    # Attach a personal LinkedIn URL when the slug clearly matches a name.
    personal = [u for u in linkedin_urls if "/in/" in u]
    for member in members:
        slug = member["name"].lower().replace(" ", "-")
        for url in personal:
            if slug in url.lower():
                member["linkedin_url"] = url
                break
    return members


ICP_HINTS = (
    ("developer", "Developers and engineering teams"),
    ("api", "Developers building with APIs"),
    ("backend", "Developers building backend applications"),
    ("enterprise", "Enterprise teams"),
    ("startup", "Startups and growing companies"),
    ("business", "Businesses and operations teams"),
    ("creator", "Creators and content teams"),
    ("sales team", "Sales and revenue teams"),
    ("support team", "Customer support teams"),
)


def guess_icp(text: str) -> str:
    low = text.lower()
    for keyword, icp in ICP_HINTS:
        if keyword in low:
            return icp
    return ""


def confidence_score(record: dict, pages_fetched: int) -> float:
    """Transparent completeness score in [0, 1]."""
    score = 0.0
    if record.get("company_overview"):
        score += 0.25
    if record.get("target_audience_icp"):
        score += 0.15
    if record.get("contact_points"):
        score += 0.20
    leaders = record.get("key_leadership") or []
    if leaders:
        score += 0.20
        # Full marks need a discoverable LinkedIn URL, per the brief.
        if any(
            (m.get("linkedin_url") if isinstance(m, dict) else m.linkedin_url)
            for m in leaders
        ):
            score += 0.10
    score += min(pages_fetched, 5) * 0.02  # up to +0.10 for crawl depth
    return round(min(score, 1.0), 2)
