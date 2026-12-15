"""The login to NASA Earthdata before a download (no network: the login of the library is replaced).

On the cluster seven jobs stopped with "no Earthdata login" nine hours after the same login had worked.
The real reason was thrown away. A login can fail for three different reasons, and they need different
answers: nothing is set up (say so), the server gives no answer (try again), the server refuses the user
name or the password (do not try again, repeated wrong logins can lock the account).
"""
import sys
from pathlib import Path

import earthaccess
import pytest
import requests
from earthaccess.exceptions import LoginAttemptFailure, LoginStrategyUnavailable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cropmap import hls  # noqa: E402


class Accepted:
    authenticated = True


def not_set_up(strategy):
    if strategy == "netrc":
        return LoginStrategyUnavailable(("No .netrc found at /home/someone/.netrc",))
    return LoginStrategyUnavailable(("Either the environment variables ... must be set",))


@pytest.fixture
def login(monkeypatch):
    """Replace the login of the library by a list of answers for the file ~/.netrc. Returns the list of calls."""
    calls = []

    def install(*answers):
        left = list(answers)

        def fake(strategy="all", **kwargs):
            calls.append(strategy)
            if strategy != "netrc":
                raise not_set_up(strategy)
            answer = left.pop(0) if len(left) > 1 else left[0]
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(earthaccess, "login", fake)
        return calls

    return install


def test_a_login_that_works_says_nothing(login, capsys):
    calls = login(Accepted())
    hls.earthdata_login(wait=0)
    assert calls == ["netrc"] and capsys.readouterr().out == ""


def test_a_server_that_gives_no_answer_is_asked_again(login, capsys):
    calls = login(requests.exceptions.ConnectTimeout("timed out"), requests.exceptions.ConnectionError("reset"),
                  Accepted())
    hls.earthdata_login(wait=0)
    assert calls.count("netrc") == 3
    out = capsys.readouterr().out
    assert "try 1 of 4" in out and "ConnectTimeout" in out and "accepted at try 3" in out


def test_the_error_names_the_real_reason_and_hides_the_login(login, monkeypatch):
    monkeypatch.setattr(earthaccess._auth, "username", "name-of-the-user")
    monkeypatch.setattr(earthaccess._auth, "password", "word-of-the-user")
    calls = login(requests.exceptions.ReadTimeout("no answer for name-of-the-user with word-of-the-user in 10 s"))
    with pytest.raises(RuntimeError) as e:
        hls.earthdata_login(tries=3, wait=0)
    text = str(e.value)
    assert calls.count("netrc") == 3
    assert "3 tries" in text and "no answer from the Earthdata server" in text and "ReadTimeout" in text
    assert "name-of-the-user" not in text and "word-of-the-user" not in text


def test_a_refused_password_is_not_tried_again(login):
    calls = login(LoginAttemptFailure(
        'Authentication with Earthdata Login failed with:\n{"error":"invalid_credentials",'
        '"error_description":"Invalid user credentials"}'))
    with pytest.raises(RuntimeError) as e:
        hls.earthdata_login(wait=0)
    assert calls.count("netrc") == 1
    assert "refused the user name or the password" in str(e.value) and "invalid_credentials" in str(e.value)


def test_another_refusal_of_the_server_is_tried_again(login):
    calls = login(LoginAttemptFailure("Authentication with Earthdata Login failed with:\n<html>503 Service "
                                      "Unavailable</html>"), Accepted())
    hls.earthdata_login(wait=0)
    assert calls.count("netrc") == 2


def test_nothing_set_up_is_said_at_once(login):
    calls = login(not_set_up("netrc"))
    with pytest.raises(RuntimeError) as e:
        hls.earthdata_login(wait=0)
    assert calls == ["netrc", "environment"]
    assert "No .netrc found" in str(e.value) and "section 3.1" in str(e.value)
