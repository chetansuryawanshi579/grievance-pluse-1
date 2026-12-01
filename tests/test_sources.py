import pytest

from src import sources


HTML = """
<h3>Status of Grievances Department-wise/State/UT between 01/01/2026 and 30/11/2026</h3>
<table id="dataTable"><tr><th>Organization Name</th><th>Received</th><th># Disposed</th><th>% Disposed</th><th>Pending 0-60 Days</th><th>Pending 60-180 Days</th><th>Pending 180-365 Days</th><th>Pending More than 1 Year</th></tr>
<tr><td>Revenue</td><td>1,200</td><td>1,000</td><td>83.33</td><td>150</td><td>40</td><td>10</td><td>0</td></tr></table>
<table id="dataTable2"><tr><th>Organization Name</th><th>Received</th><th># Disposed</th><th>% Disposed</th><th>Pending 0-60 Days</th><th>Pending 60-180 Days</th><th>Pending 180-365 Days</th><th>Pending More than 1 Year</th></tr>
<tr><td>Madhya Pradesh</td><td>52,209</td><td>40,658</td><td>77.88</td><td>6,271</td><td>3,887</td><td>1,393</td><td>0</td></tr></table>
<footer>Last Updated On: 16-11-2026</footer>
"""


def test_cpgrams_parser_extracts_aggregate_tables_and_provenance():
    result = sources.parse_cpgrams_dashboard(HTML, retrieved_at="2026-12-01T00:00:00+00:00")
    assert result["departments"][0]["organization"] == "Revenue"
    assert result["departments"][0]["received"] == 1200
    assert result["states"][0]["pending_60_180_days"] == 3887
    assert result["metadata"]["data_period_end"] == "30/11/2026"
    assert result["metadata"]["source_page_updated"] == "16-11-2026"
    assert result["metadata"]["retrieved_at"].startswith("2026-12-01")


def test_cpgrams_parser_fails_closed_on_changed_page_shape():
    with pytest.raises(sources.PublicSourceError):
        sources.parse_cpgrams_dashboard("<html><p>Dashboard temporarily changed</p></html>")


def test_lgd_rows_keep_codes_and_mirror_metadata(monkeypatch):
    payload = {
        "success": True,
        "data": [{"code": "23", "name": "Madhya Pradesh", "type": "S"}],
        "meta": {"source_date": "30Nov2026", "attribution": {
            "source": "Ministry of Panchayati Raj — LGD", "lgd_url": sources.LGD_OFFICIAL,
            "data_mirror_url": "https://github.com/ramSeraph/opendata", "license": "GODL-India"}},
    }
    monkeypatch.setattr(sources, "_read_json", lambda _url: payload)
    result = sources.fetch_lgd_states()
    assert result["rows"][0]["lgd_code"] == "23"
    assert result["metadata"]["source_updated"] == "30Nov2026"
    assert "independent community mirror" in result["metadata"]["source_name"]


def test_lgd_district_code_validation_rejects_query_injection():
    with pytest.raises(ValueError):
        sources.fetch_lgd_districts("23&state=1")
