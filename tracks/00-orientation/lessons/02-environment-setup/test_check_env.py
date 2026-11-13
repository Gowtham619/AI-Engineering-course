from check_env import api_key_set, python_ok, report


def test_python_version_check():
    assert python_ok((3, 11, 0))
    assert python_ok((3, 14, 2, "final", 0))
    assert not python_ok((3, 10, 9))


def test_api_key_detection_ignores_empty_values():
    assert api_key_set({"ANTHROPIC_API_KEY": "x"})
    assert not api_key_set({"ANTHROPIC_API_KEY": ""})
    assert not api_key_set({})


def test_report_marks_only_the_key_as_optional():
    checks = report((3, 12), {})
    assert [required for _, _, required in checks] == [True, True, True, False]
    assert checks[0][1] is True and checks[-1][1] is False
