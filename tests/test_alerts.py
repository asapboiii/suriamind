from suriamind.alerts import telegram, templates


def test_cv_fault_message_content():
    msg = templates.cv_fault("Panel-C", "bird_droppings", 91.2, "warning", "Clean it")
    assert "Panel-C" in msg and "Bird Droppings" in msg and "91.2%" in msg


def test_cv_fault_message_handles_heuristic_confidence():
    assert "heuristic" in templates.cv_fault("P", "dust", None, "warning", "x")


def test_decision_message():
    assert "STORE" in templates.decision("store", "Battery low", 95)


def test_telegram_disabled_without_credentials():
    assert telegram.send_text("hello") is False
    assert telegram.send_photo("x.jpg", "cap") is False


def test_dynamic_text_is_escaped_for_telegram_html():
    msg = templates.decision("store", "battery < 20% & cloudy", 90)
    assert "battery &lt; 20% &amp; cloudy" in msg and "<b>" in msg
    assert "&lt;script&gt;" in templates.agent_note("<script>")
    assert "Tom &amp; Jerry" in templates.morning("Tom & Jerry", 10, "11 AM – 2 PM", 50)
    assert "&lt;x&gt;" in templates.cv_fault("<x>", "dust", 90, "warning", "clean")


def test_every_template_uses_only_bold_and_italic_tags():
    import re
    msgs = [templates.connected(), templates.agent_note("hi"), templates.morning("A", 1, "x", 1),
            templates.decision("sell", "r", 1), templates.cv_fault("P", "dust", None, "warning", "r"),
            templates.daily_report(1, 1, 1, 1, 1, None), templates.anomaly(1, 2, "critical", "m")]
    for m in msgs:
        assert set(re.findall(r"</?(\w+)>", m)) <= {"b", "i"}
