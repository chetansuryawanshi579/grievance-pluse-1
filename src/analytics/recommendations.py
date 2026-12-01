"""Editable playbook suggestions tied to reviewable evidence."""
from __future__ import annotations

PLAYBOOK = {
    "verification": ("Review the pending verification queue and service capacity.", "District service team", "Weekly pending-queue count"),
    "portal": ("Investigate portal errors and the affected submission time window.", "Digital service team", "Failed submissions per week"),
    "record": ("Review record reconciliation and status-update steps between systems.", "Service records team", "Unresolved mismatch count"),
    "default": ("Review the supporting cases with the service team and agree a measurable follow-up.", "Relevant service team", "Weekly complaints about this issue"),
}


def suggestions(label: str) -> list[dict[str, str]]:
    lowered = label.lower()
    key = "verification" if "verification" in lowered or "certificate" in lowered else "portal" if "portal" in lowered else "record" if "record" in lowered or "status" in lowered else "default"
    action, owner, measure = PLAYBOOK[key]
    return [{"action": action, "owner": owner, "measure": measure,
             "evidence": "Approved demo playbook pattern; local outcome evidence is unknown.",
             "confidence": "Medium", "requires_review": "Yes, officer must confirm and edit before use."}]
