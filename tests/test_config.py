from suriamind.config import get_paths, get_settings


def test_paths_follow_suriamind_home(tmp_path):
    p = get_paths()
    assert p.root == tmp_path
    assert p.models == tmp_path / "artifacts" / "models"
    p.ensure()
    assert p.data_raw.is_dir() and p.uploads.is_dir()


def test_settings_defaults_and_overrides(monkeypatch):
    s = get_settings()
    assert s.latitude == 3.0738 and s.longitude == 101.5183
    assert not s.llm_enabled and not s.telegram_enabled
    monkeypatch.setenv("BATTERY_LOW_PCT", "30")
    assert get_settings().battery_low_pct == 30


def test_placeholder_keys_do_not_enable_llm(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "your_deepseek_api_key_here")
    assert not get_settings().llm_enabled
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-real")
    assert get_settings().llm_enabled
