from app.regression.runner import decide_status, is_regression


def test_decide_status():
    assert decide_status("Reliable", 0.9, True, False, False) == "passed"
    assert decide_status("Reliable", 0.9, False, False, False) == "needs_review"
    assert decide_status("Needs Review", 0.9, True, False, False) == "needs_review"
    assert decide_status("Unreliable", 0.9, True, False, False) == "failed"
    assert decide_status("Reliable", 0.3, True, False, False) == "failed"
    assert decide_status("Reliable", 0.9, True, True, False) == "failed"      # abstained unexpectedly
    assert decide_status("Reliable", 0.0, True, True, True) == "passed"       # expected abstention
    assert decide_status("Reliable", 0.9, True, False, True) == "failed"


def test_is_regression():
    assert is_regression(None, 0.5, "failed") == (False, None)
    assert is_regression({"overall_score": 0.9, "status": "passed"}, 0.88, "passed") == (False, -0.02)
    assert is_regression({"overall_score": 0.9, "status": "passed"}, 0.80, "passed") == (True, -0.1)
    assert is_regression({"overall_score": 0.8, "status": "passed"}, 0.8, "needs_review")[0] is True
    assert is_regression({"overall_score": 0.5, "status": "failed"}, 0.9, "passed") == (False, 0.4)
