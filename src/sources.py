"""Small, provenance-first clients for public government data sources.

The LGD API used here is a community mirror of the Ministry of Panchayati Raj
directory. The payload includes the LGD source date and mirror attribution; the
UI must keep that distinction visible. CPGRAMS statistics are read from its
public aggregate dashboard and never include individual grievance text.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html.parser import HTMLParser
import json
import re
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


LGD_MIRROR = "https://india-lgd-index-api.vercel.app"
LGD_OFFICIAL = "https://lgdirectory.gov.in/"
LGD_CATALOG = "https://data.gov.in/catalog/local-government-directory-lgd"
CPGRAMS_DASHBOARD = "https://pgportal.gov.in/darpgdashboard"
USER_AGENT = "GrievancePulse/1.0 (public-data prototype)"


class PublicSourceError(RuntimeError):
    """A public source was unavailable or returned an unexpected payload."""


def _retrieved_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_url(url: str, limit: int = 8_000_000) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json,text/html;q=0.9,*/*;q=0.8"})
    try:
        with urlopen(request, timeout=18) as response:
            if response.status != 200:
                raise PublicSourceError(f"Source returned HTTP {response.status}.")
            payload = response.read(limit + 1)
    except (URLError, TimeoutError, OSError) as exc:
        raise PublicSourceError(f"Source request failed ({type(exc).__name__}).") from exc
    if len(payload) > limit:
        raise PublicSourceError("Source response exceeded the safe size limit.")
    return payload


def _read_json(url: str) -> dict[str, Any]:
    try:
        payload = json.loads(_read_url(url, limit=4_000_000).decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublicSourceError("Source returned invalid JSON.") from exc
    if not isinstance(payload, dict) or payload.get("success") is False:
        raise PublicSourceError("Source returned an unsuccessful response.")
    return payload


def _lgd_rows(payload: dict[str, Any], entity: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rows = payload.get("data")
    meta = payload.get("meta")
    if not isinstance(rows, list) or not rows or not isinstance(meta, dict):
        raise PublicSourceError("LGD mirror response is missing rows or source metadata.")
    normalized: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("code") or not row.get("name"):
            continue
        item = {"lgd_code": str(row["code"]), "name": str(row["name"]).strip()}
        if entity == "state":
            item["type"] = str(row.get("type", "")).strip()
            item["name_local"] = str(row.get("name_local", "")).strip()
        else:
            item["state_code"] = str(row.get("state_code", "")).strip()
        normalized.append(item)
    if not normalized:
        raise PublicSourceError("LGD mirror response contains no valid geography rows.")
    attribution = meta.get("attribution") if isinstance(meta.get("attribution"), dict) else {}
    metadata = {
        "source_name": "Local Government Directory via independent community mirror",
        "source_url": LGD_MIRROR,
        "official_url": str(attribution.get("lgd_url") or LGD_OFFICIAL),
        "catalog_url": LGD_CATALOG,
        "license": str(attribution.get("license") or "See source terms"),
        "attribution": str(attribution.get("source") or "Ministry of Panchayati Raj — Local Government Directory").replace("\ufffd", "—"),
        "mirror_url": str(attribution.get("data_mirror_url") or LGD_MIRROR),
        "source_updated": str(meta.get("source_date") or "Not supplied by source"),
        "source_ingested_at": str(meta.get("ingested_at") or "Not supplied by source"),
        "retrieved_at": _retrieved_at(),
        "row_count": len(normalized),
        "coverage": "All states and union territories" if entity == "state" else "All districts" if not meta.get("state") else f"Districts in LGD state code {meta.get('state')}",
    }
    return normalized, metadata


def fetch_lgd_states() -> dict[str, Any]:
    """Fetch all state/UT names and official LGD codes from the mirror."""
    rows, metadata = _lgd_rows(_read_json(f"{LGD_MIRROR}/v1/states"), "state")
    return {"rows": rows, "metadata": metadata}


def fetch_lgd_districts(state_code: str | None = None) -> dict[str, Any]:
    """Fetch all districts or those for one numeric LGD state code."""
    if state_code is not None and not re.fullmatch(r"\d{1,8}", str(state_code)):
        raise ValueError("State code must contain digits only.")
    query = f"?{urlencode({'state': str(state_code)})}" if state_code is not None else ""
    rows, metadata = _lgd_rows(_read_json(f"{LGD_MIRROR}/v1/districts{query}"), "district")
    return {"rows": rows, "metadata": metadata}


class _DashboardTableParser(HTMLParser):
    """Collect only the two documented aggregate tables on the CPGRAMS page."""

    target_ids = {"dataTable", "dataTable2"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: dict[str, list[list[str]]] = {}
        self.table_id: str | None = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "table" and values.get("id") in self.target_ids:
            self.table_id = str(values["id"])
            self.tables.setdefault(self.table_id, [])
        elif self.table_id and tag == "tr":
            self.row = []
        elif self.table_id and tag in {"th", "td"}:
            self.cell = []
        elif self.table_id and tag in {"br", "p"} and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.table_id and tag in {"th", "td"} and self.cell is not None:
            text = re.sub(r"\s+", " ", " ".join(self.cell)).strip()
            if self.row is not None:
                self.row.append(text)
            self.cell = None
        elif self.table_id and tag == "tr" and self.row is not None:
            if any(self.row):
                self.tables[self.table_id].append(self.row)
            self.row = None
        elif tag == "table" and self.table_id:
            self.table_id = None


def _number(value: str) -> int | float | None:
    cleaned = value.strip().replace(",", "").replace("%", "")
    if not cleaned:
        return None
    try:
        number = float(cleaned)
        return int(number) if number.is_integer() else number
    except ValueError:
        return None


def _records(table: list[list[str]]) -> list[dict[str, Any]]:
    if not table:
        return []
    header_index = next((index for index, row in enumerate(table)
                         if len(row) >= 7 and "Organization Name" in row[0] and "Received" in row[1]), None)
    if header_index is None:
        return []
    output = []
    for row in table[header_index + 1:]:
        if len(row) < 7 or not row[0].strip():
            continue
        output.append({
            "organization": row[0].strip(),
            "received": _number(row[1]),
            "disposed": _number(row[2]),
            "disposed_percent": _number(row[3]),
            "pending_0_60_days": _number(row[4]),
            "pending_60_180_days": _number(row[5]),
            "pending_180_365_days": _number(row[6]),
            "pending_more_than_1_year": _number(row[7]) if len(row) > 7 else None,
        })
    return output


def parse_cpgrams_dashboard(html: str, retrieved_at: str | None = None) -> dict[str, Any]:
    """Parse official CPGRAMS department and State/UT aggregate tables."""
    parser = _DashboardTableParser()
    parser.feed(html)
    departments = _records(parser.tables.get("dataTable", []))
    states = _records(parser.tables.get("dataTable2", []))
    if not departments or not states:
        raise PublicSourceError("CPGRAMS dashboard did not contain both expected aggregate tables.")
    period = re.search(
        r"Status of Grievances Department-wise/State/UT between\s*(\d{2}/\d{2}/\d{4})\s*and\s*(\d{2}/\d{2}/\d{4})",
        html, flags=re.IGNORECASE,
    )
    source_updated = re.search(r"Last Updated On\s*:?\s*(\d{2}-\d{2}-\d{4})", html, flags=re.IGNORECASE)
    metadata = {
        "source_name": "CPGRAMS public dashboard — Government of India, DARPG",
        "source_url": CPGRAMS_DASHBOARD,
        "official_owner": "Department of Administrative Reforms and Public Grievances",
        "data_period_start": period.group(1) if period else "Not supplied by source",
        "data_period_end": period.group(2) if period else "Not supplied by source",
        "source_page_updated": source_updated.group(1) if source_updated else "Not supplied by source",
        "retrieved_at": retrieved_at or _retrieved_at(),
        "coverage": "Aggregate State/UT and central department statistics; no individual grievance text",
    }
    return {"departments": departments, "states": states, "metadata": metadata}


def fetch_cpgrams_dashboard() -> dict[str, Any]:
    """Fetch and parse the official public aggregate dashboard."""
    payload = _read_url(CPGRAMS_DASHBOARD)
    try:
        html = payload.decode("utf-8", errors="replace")
    except Exception as exc:  # defensive for unusual byte-like test adapters
        raise PublicSourceError("CPGRAMS response could not be decoded.") from exc
    return parse_cpgrams_dashboard(html)
