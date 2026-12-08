"""Smoke tests: the Streamlit app renders every tab without exceptions."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def test_dashboard_renders_without_exceptions():
    at = _run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 8


def test_dashboard_first_innings_mode_and_preset_buttons():
    at = _run()
    at.radio[0].set_value("1st Innings — Live Projected Score").run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio[0].set_value("2nd Innings — Chase Win Probability").run()
    preset = next(b for b in at.button if "Chepauk" in b.label)
    preset.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["live_wkts"] == 6


def test_new_analytics_tabs_render_and_respond_to_input():
    at = _run()
    # Next Ball tab: pick a specific batter/bowler and re-run
    at.selectbox(key="nb_batter").select("V Kohli").run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox(key="nb_bowler").select("JJ Bumrah").run()
    assert not at.exception, [e.value for e in at.exception]
    # Player Impact: switch to bowlers and to all seasons
    at.radio(key="pi_role").set_value("Bowlers").run()
    at.selectbox(key="pi_scope").select("All seasons").run()
    assert not at.exception, [e.value for e in at.exception]
    # Phase Analytics: restrict to 2nd innings
    at.radio(key="ph_inn").set_value("2nd").run()
    assert not at.exception, [e.value for e in at.exception]
