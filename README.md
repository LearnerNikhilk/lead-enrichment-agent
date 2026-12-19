# Autonomous Lead Enrichment Agent

AI Engineer Intern take-home assignment (SoftwareBrio).

Given a list of company domains, the agent crawls each company's public
web presence, strips it down to clean text, and extracts structured
intelligence: company overview, target audience / ICP, public contact
emails, key leadership (with LinkedIn URLs when discoverable), and a
data confidence score.

## Architecture

```
main.py                              CLI entry point
lead_enrichment_agent/
  crawler.py     Step 1: homepage + subpage discovery (/about, /team,
                 /company, /contact, /pricing ...), polite delays,
                 optional Playwright headless rendering for JS pages
  extractor.py   Step 2: HTML -> clean text (scripts/styles/SVG/nav
                 stripped, deduped, capped) + deterministic field
                 heuristics (emails, LinkedIn URLs, leadership)
  llm.py         Step 3: OpenAI-compatible LLM extraction with a
                 strict JSON schema, token + cost tracking, and
                 optional Tavily search for founder LinkedIn URLs
  pipeline.py    Orchestration with per-domain error isolation
  models.py      Structured output schema + provenance metadata
tests/           Unit tests for the extraction layer (no network)
output.json      Sample output for postman.com, supabase.com, vapi.ai
output.csv       Same sample output in CSV form
```

### How each requirement is met

| Requirement | Implementation |
|---|---|
| Automated browsing & subpage discovery | `crawler.py` discovers relevant links from the homepage, falls back to candidate paths, prioritises about/team/company/contact pages |
| JS-rendered content | `--use-playwright` renders thin/JS-shell pages in headless Chromium |
| Token optimisation | Raw HTML is never sent to the LLM; only cleaned, deduped, length-capped text (max 12k chars/domain) |
| Structured LLM output | Strict JSON schema prompt, temperature 0, `response_format=json_object`, output validated against a Pydantic `ExtractionSchema` before merging |
| Fallback & resilience | 404s, timeouts, bot blocks (401/403/429), non-HTML and LLM failures are recorded per domain; the run never crashes and always emits a record |
| No-key fallback | Without an API key, a deterministic extractor still produces overview/ICP/contacts/leadership from page content |
| Cost tracking (bonus) | Prompt/completion tokens + estimated USD cost logged per domain and totalled in the CLI |
| Search integration (bonus) | Optional Tavily lookup fills missing founder LinkedIn URLs when `TAVILY_API_KEY` is set |

Leadership extraction is deliberately conservative: customer-story and
investor pages name other companies' executives, so only
about/team/company pages are mined and ambiguous matches are dropped
rather than guessed. Nothing in the output is invented — every field
traces to text on the fetched pages (see `pages_fetched` per record).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then add your LLM API key
```

### Environment variables (`.env`)

OpenAI, Anthropic (native Messages API), Groq, Together AI, or a local
Ollama server all work:

```env
LLM_API_KEY=sk-...                       # or gsk_... for Groq
LLM_BASE_URL=https://api.openai.com/v1   # Groq: https://api.groq.com/openai/v1
LLM_MODEL=gpt-4o-mini                    # Groq: llama-3.3-70b-versatile
# Anthropic alternative:
# LLM_PROVIDER=anthropic
# LLM_API_KEY=sk-ant-...
# LLM_MODEL=claude-3-5-haiku-latest
# TAVILY_API_KEY=tvly-...                # optional, LinkedIn search bonus
```

If no key is configured the agent still runs end-to-end using its
deterministic fallback extractor (the committed `output.json` sample
was generated that way; add a key and re-run for full LLM extraction).

Headless rendering is auto-enabled when Playwright is installed; install
the browser binary once:

```bash
playwright install chromium
```

## Run

```bash
python main.py postman.com supabase.com vapi.ai
python main.py --output output.json --csv output.csv postman.com supabase.com vapi.ai
python main.py --use-playwright postman.com
```

## Output schema

```json
{
  "domain": "postman.com",
  "company_overview": "2-sentence summary",
  "target_audience_icp": "Developers and engineering teams",
  "contact_points": ["info@postman.com"],
  "key_leadership": [
    {"name": "Abhinav Asthana", "role": "CEO", "linkedin_url": ""}
  ],
  "data_confidence_score": 0.9,
  "pages_fetched": ["https://postman.com", "..."],
  "extraction_method": "llm:gpt-4o-mini+heuristic-merge",
  "errors": [],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0,
            "estimated_cost_usd": 0.0, "model": "gpt-4o-mini"}
}
```

## Tests

```bash
python -m pytest tests/ -q
```
