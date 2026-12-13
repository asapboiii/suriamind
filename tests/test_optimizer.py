import pytest

from suriamind.evaluation.scenarios import run_rule_scenarios
from suriamind.optimizer.rules import decide


@pytest.mark.parametrize("battery,forecast,price,output,expected", [
    (10, 20, 0.50, 3, "store"),    # low battery always wins
    (95, 20, 0.50, 3, "sell"),     # full + expensive grid
    (95, 20, 0.20, 3, "use"),      # full but cheap grid
    (40, 5, 0.38, 1, "store"),     # cloudy day ahead
    (70, 20, 0.38, 4, "use"),      # normal sunny day
    (40, 20, 0.38, 0, "store"),    # night, battery kept as a reserve
    (75, 20, 0.38, 0, "use"),      # night, charged battery powers the home
])
def test_decision_rules(battery, forecast, price, output, expected):
    assert decide(battery, forecast, price, output).decision == expected


def test_threshold_comes_from_settings(monkeypatch):
    monkeypatch.setenv("BATTERY_LOW_PCT", "50")
    assert decide(45, 20, 0.3, 3).decision == "store"


def test_all_documented_scenarios_pass():
    rows = run_rule_scenarios()
    failed = [r["name"] for r in rows if not r["passed"]]
    assert not failed, failed
