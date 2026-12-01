import pandas as pd

from src.analytics.alerts import emerging_alerts


def test_alert_explains_latest_count_against_four_week_average():
    dates, ids = [], []
    for week in range(5):
        count = 2 if week < 4 else 6
        for item in range(count):
            dates.append(pd.Timestamp("2026-10-05") + pd.Timedelta(weeks=week, days=item % 4))
            ids.append(f"C-{week}-{item}")
    frame = pd.DataFrame({"case_id": ids, "submitted_at": dates, "district": ["North"] * len(ids)})
    membership = {case_id: "cluster-1" for case_id in ids}
    alerts = emerging_alerts(frame, membership, minimum_cases=5, spike_multiplier=1.5, location_minimum=5)
    assert len(alerts) == 1
    assert alerts.iloc[0]["latest_count"] == 6
    assert alerts.iloc[0]["prior_four_week_average"] == 2
    assert alerts.iloc[0]["districts"] == "North (6)"
    assert pd.isna(alerts.iloc[0]["rate_per_1000"])


def test_alert_rate_requires_consistent_period_denominator():
    rows = []
    for week in range(5):
        for item in range(2 if week < 4 else 6):
            rows.append({"case_id": f"C-{week}-{item}",
                         "submitted_at": pd.Timestamp("2026-10-05") + pd.Timedelta(weeks=week, days=item % 4),
                         "district": "North", "service": "Certificate", "service_volume": 1000})
    frame = pd.DataFrame(rows)
    membership = {case_id: "cluster-1" for case_id in frame["case_id"]}
    alerts = emerging_alerts(frame, membership, minimum_cases=5, spike_multiplier=1.5, location_minimum=5)
    assert alerts.iloc[0]["rate_per_1000"] == 6.0
    assert alerts.iloc[0]["rate_denominator"] == 1000
