"""Franchise branding shared by the dashboard and the training pipeline."""
from __future__ import annotations

ACTIVE_TEAMS = [
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Sunrisers Hyderabad",
    "Rajasthan Royals",
    "Delhi Capitals",
    "Punjab Kings",
    "Gujarat Titans",
    "Lucknow Super Giants",
]

TEAM_META = {
    "Mumbai Indians":              {"abbr": "MI",   "color": "#0074D9"},
    "Chennai Super Kings":         {"abbr": "CSK",  "color": "#F9CD05"},
    "Royal Challengers Bengaluru": {"abbr": "RCB",  "color": "#EF4444"},
    "Kolkata Knight Riders":       {"abbr": "KKR",  "color": "#A855F7"},
    "Sunrisers Hyderabad":         {"abbr": "SRH",  "color": "#F97316"},
    "Rajasthan Royals":            {"abbr": "RR",   "color": "#EC4899"},
    "Delhi Capitals":              {"abbr": "DC",   "color": "#3B82F6"},
    "Punjab Kings":                {"abbr": "PBKS", "color": "#DC2626"},
    "Gujarat Titans":              {"abbr": "GT",   "color": "#38BDF8"},
    "Lucknow Super Giants":        {"abbr": "LSG",  "color": "#06B6D4"},
}


def team_color(name: str, fallback: str = "#F9CD05") -> str:
    return TEAM_META.get(name, {}).get("color", fallback)


def team_abbr(name: str) -> str:
    if name in TEAM_META:
        return TEAM_META[name]["abbr"]
    return "".join(w[0] for w in str(name).split()[:3]).upper()
