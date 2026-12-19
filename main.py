"""CLI entry point for the Autonomous Lead Enrichment Agent.

Usage:
    python main.py postman.com supabase.com vapi.ai
    python main.py --output output.json postman.com supabase.com vapi.ai
    python main.py --csv output.csv postman.com supabase.com vapi.ai
    python main.py --use-playwright postman.com   # JS rendering fallback
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys

from lead_enrichment_agent.pipeline import enrich_domains


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (avoids a hard python-dotenv dependency)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent"
    )
    parser.add_argument("domains", nargs="+", help="Company domains to enrich")
    parser.add_argument(
        "--output", default="output.json", help="JSON output path (default output.json)"
    )
    parser.add_argument("--csv", default="", help="Optional CSV output path")
    parser.add_argument(
        "--use-playwright",
        action="store_true",
        help="Render JS-heavy pages with headless Chromium (needs playwright)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv()

    records = enrich_domains(args.domains, use_playwright=args.use_playwright)
    payload = [record.to_dict() for record in records]

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {len(payload)} records to {args.output}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "domain", "company_overview", "target_audience_icp",
                    "contact_points", "key_leadership",
                    "data_confidence_score", "extraction_method",
                ]
            )
            for record in payload:
                writer.writerow(
                    [
                        record["domain"],
                        record["company_overview"],
                        record["target_audience_icp"],
                        "; ".join(record["contact_points"]),
                        "; ".join(
                            f"{m['name']} ({m['role']})"
                            for m in record["key_leadership"]
                        ),
                        record["data_confidence_score"],
                        record["extraction_method"],
                    ]
                )
        print(f"Wrote CSV to {args.csv}")

    total_cost = sum(r["usage"]["estimated_cost_usd"] for r in payload)
    total_tokens = sum(
        r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"]
        for r in payload
    )
    print(f"LLM usage: {total_tokens} tokens, estimated cost ${total_cost:.6f}")
    for record in payload:
        print(
            f"- {record['domain']}: confidence "
            f"{record['data_confidence_score']:.2f}, "
            f"{len(record['pages_fetched'])} pages, "
            f"{len(record['contact_points'])} contacts, "
            f"{len(record['key_leadership'])} leaders"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
