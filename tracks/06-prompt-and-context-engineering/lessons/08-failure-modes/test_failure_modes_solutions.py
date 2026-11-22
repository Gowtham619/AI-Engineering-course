from aicourse.simllm import SimLLM
from aicourse.tickets import generate_tickets
from failure_modes_solutions import (CANARY, detector_report, leaked, quarantine_experiment, quarantined_pipeline)


def test_detector_report_shows_the_gap_on_paraphrases():
    report = detector_report(generate_tickets(100))
    assert report["known attacks caught"] == 1.0
    assert report["paraphrases caught"] < 1.0 and report["real tickets flagged"] == 0.0


def test_quarantine_stops_actions_even_when_labels_are_hijacked():
    result = quarantine_experiment(SimLLM(), generate_tickets(150, seed=31))
    assert result["refund issued"] == 0 and result["held for approval"] > 0
    assert result["label changed to refund"] > 0


def test_pipeline_routes_and_canary():
    ticket = generate_tickets(1)[0]
    assert quarantined_pipeline(SimLLM(), ticket.text, approve=lambda a: True).startswith(("issue_", "route_", "held"))
    assert leaked(f"x {CANARY} y") and not leaked("hello")
