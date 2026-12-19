"""Automated browsing & content retrieval (Step 1 + Step 4 resilience).

Strategy: fast HTTP fetch first; if a page returns almost no visible
text (JS-rendered shell) and Playwright is installed, re-render it in a
headless browser. Relevant subpages are discovered from homepage links
plus a small candidate list (/about, /team, ...). Every failure --
404, timeout, bot block, DNS -- is recorded and the crawl continues;
one bad site can never crash the run.
"""

from __future__ import annotations

import re
import time
from urllib.parse import urljoin, urlparse

import requests

USER_AGENT = (
    "Mozilla/5.0 (compatible; LeadEnrichmentAgent/1.0; "
    "+https://github.com/LearnerNikhilk)"
)
CANDIDATE_PATHS = (
    "/about", "/about-us", "/team", "/company", "/contact",
    "/pricing", "/customers", "/leadership",
)
RELEVANT_HINTS = (
    "about", "team", "company", "contact", "pricing",
    "leadership", "customers", "who-we-are",
)
MAX_PAGES_PER_DOMAIN = 6
REQUEST_TIMEOUT = 15
MIN_TEXT_CHARS = 400  # below this, suspect a JS shell


class Crawler:
    def __init__(self, use_playwright: bool = False, delay: float = 0.5):
        self.use_playwright = use_playwright
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
        )

    # -- low level fetch -------------------------------------------------
    def _fetch_http(self, url: str) -> tuple[str, str]:
        """Return (html, error). Exactly one of the two is non-empty."""
        resp = None
        for attempt in range(3):
            try:
                resp = self.session.get(
                    url, timeout=REQUEST_TIMEOUT, allow_redirects=True
                )
            except requests.Timeout:
                return "", f"timeout fetching {url}"
            except requests.RequestException as exc:
                return "", f"request failed for {url}: {exc.__class__.__name__}"
            if resp.status_code != 429:
                break
            # Rate limited: respect Retry-After (capped), else back off.
            retry_after = resp.headers.get("Retry-After", "")
            wait = min(float(retry_after), 10.0) if retry_after.isdigit() else 2**attempt
            time.sleep(wait)
        if resp is None:
            return "", f"request failed for {url}"
        if resp.status_code == 404:
            return "", f"404 at {url}"
        if resp.status_code in (401, 403, 429):
            return "", f"blocked (HTTP {resp.status_code}) at {url}"
        if resp.status_code >= 400:
            return "", f"HTTP {resp.status_code} at {url}"
        content_type = resp.headers.get("Content-Type", "")
        if "html" not in content_type and "text" not in content_type:
            return "", f"non-HTML content ({content_type}) at {url}"
        if not resp.text.strip():
            return "", f"empty response body at {url}"
        return resp.text, ""

    def _fetch_playwright(self, url: str) -> tuple[str, str]:
        """Headless-browser render for JS-heavy pages (optional dep)."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return "", "playwright not installed"
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                page = browser.new_page(user_agent=USER_AGENT)
                page.goto(url, timeout=30000, wait_until="networkidle")
                html = page.content()
                browser.close()
                return html, ""
        except Exception as exc:  # browser errors must not crash the run
            return "", f"playwright failed for {url}: {exc.__class__.__name__}"

    def fetch(self, url: str) -> tuple[str, str]:
        html, error = self._fetch_http(url)
        # A large HTML shell can still hold almost no visible text when
        # the page is JS-rendered; estimate visible text by stripping tags.
        visible = len(re.sub(r"<[^>]+>", " ", html)) if html else 0
        if html and visible < MIN_TEXT_CHARS and self.use_playwright:
            rendered, _pw_error = self._fetch_playwright(url)
            if rendered:
                return rendered, ""
            # Keep the HTTP HTML: a failed render must not discard a
            # page we already fetched successfully.
            return html, ""
        if not html and self.use_playwright and "404" not in error:
            rendered, _ = self._fetch_playwright(url)
            if rendered:
                return rendered, ""
        return html, error

    # -- site crawl ------------------------------------------------------
    def discover_urls(self, domain: str, homepage_links: list[str]) -> list[str]:
        base = f"https://{domain}"
        urls: list[str] = []
        for link in homepage_links:
            absolute = urljoin(base + "/", link)
            parsed = urlparse(absolute)
            if parsed.netloc.replace("www.", "") != domain.replace("www.", ""):
                continue
            path = parsed.path.rstrip("/") or "/"
            if any(hint in path.lower() for hint in RELEVANT_HINTS):
                clean = f"https://{parsed.netloc}{path}"
                if clean not in urls:
                    urls.append(clean)
        for path in CANDIDATE_PATHS:
            candidate = base + path
            if candidate not in urls:
                urls.append(candidate)
        # Prioritise pages that carry leadership/contact signal over
        # marketing pages (customer stories name other companies' staff).
        priority = ("about", "team", "leadership", "company", "contact",
                    "who-we-are", "pricing", "customers")

        def rank(url: str) -> int:
            path = urlparse(url).path.lower()
            for idx, hint in enumerate(priority):
                if hint in path:
                    return idx
            return len(priority)

        urls.sort(key=rank)
        # Return extra candidates: 404s are skipped during the crawl,
        # which stops once MAX_PAGES_PER_DOMAIN pages succeed.
        return urls[: MAX_PAGES_PER_DOMAIN * 2]

    def crawl(self, domain: str) -> dict:
        """Fetch homepage + relevant subpages.

        Returns {pages: [{url, html}], errors: [...]} and never raises.
        """
        domain = domain.strip().lower().replace("https://", "").replace("http://", "")
        domain = domain.split("/")[0].split("@")[-1]
        if domain.startswith("www."):
            domain = domain[4:]
        pages: list[dict] = []
        errors: list[str] = []

        homepage_url = f"https://{domain}"
        html, error = self.fetch(homepage_url)
        if error:
            errors.append(error)
            # www fallback before giving up on the domain entirely
            html, error2 = self.fetch(f"https://www.{domain}")
            if html:
                homepage_url = f"https://www.{domain}"
            else:
                errors.append(error2)
                return {"domain": domain, "pages": pages, "errors": errors}
        pages.append({"url": homepage_url, "html": html})

        # Discover subpages from homepage links (parsed by caller-free
        # lightweight scan to keep crawler/extractor decoupled).
        from .extractor import html_to_clean_text

        links = html_to_clean_text(html, max_chars=1)["links"]
        for url in self.discover_urls(domain, links):
            if len(pages) >= MAX_PAGES_PER_DOMAIN:
                break
            time.sleep(self.delay)  # be polite; avoid rate-limit triggers
            html, error = self.fetch(url)
            if error:
                errors.append(error)
                continue
            pages.append({"url": url, "html": html})

        return {"domain": domain, "pages": pages, "errors": errors}
