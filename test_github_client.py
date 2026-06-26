"""
Unit tests for GitHubClient, using mocked HTTP responses so they run
without needing a live GitHub token or API quota.

Run with:
    python -m pytest test_github_client.py -v
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from github_client import GitHubClient


def _mock_response(json_data, status_code=200, text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.json.return_value = json_data
    resp.text = text
    return resp


def _make_issue(number, days_old, comments=0, labels=None, updated_days_ago=None):
    """Helper to build a fake GitHub issue payload."""
    now = datetime.now(timezone.utc)
    updated = now - timedelta(days=updated_days_ago if updated_days_ago is not None else days_old)
    return {
        "number": number,
        "title": f"Issue {number}",
        "comments": comments,
        "labels": [{"name": l} for l in (labels or [])],
        "created_at": (now - timedelta(days=days_old)).isoformat().replace("+00:00", "Z"),
        "updated_at": updated.isoformat().replace("+00:00", "Z"),
        "html_url": f"https://github.com/o/r/issues/{number}",
        "state": "open",
    }


class TestListRepos:
    def test_shapes_repo_data_correctly(self):
        client = GitHubClient(token="fake-token")
        payload = [
            {
                "name": "cool-repo",
                "description": "A cool repo",
                "stargazers_count": 42,
                "forks_count": 7,
                "language": "Python",
                "updated_at": "2026-01-01T00:00:00Z",
                "html_url": "https://github.com/user/cool-repo",
            }
        ]
        with patch.object(client.session, "get", return_value=_mock_response(payload)):
            repos = client.list_repos("user", limit=1)
        assert len(repos) == 1
        assert repos[0]["name"] == "cool-repo"
        assert repos[0]["stars"] == 42


class TestErrorHandling:
    def test_401_raises_permission_error(self):
        client = GitHubClient(token="bad-token")
        with patch.object(client.session, "get", return_value=_mock_response({}, status_code=401)):
            with pytest.raises(PermissionError):
                client.list_repos("user")

    def test_404_raises_file_not_found(self):
        client = GitHubClient(token="fake-token")
        with patch.object(client.session, "get", return_value=_mock_response({}, status_code=404)):
            with pytest.raises(FileNotFoundError):
                client.get_repo_info("owner", "nonexistent-repo")

    def test_rate_limit_raises_runtime_error(self):
        client = GitHubClient(token=None)
        resp = _mock_response({}, status_code=403, text="API rate limit exceeded for 1.2.3.4")
        with patch.object(client.session, "get", return_value=resp):
            with pytest.raises(RuntimeError, match="rate limit"):
                client.list_repos("user")


class TestTriageStaleIssues:
    """The 'smart' tool -- this is the part worth testing carefully."""

    def test_old_bug_with_no_label_engagement_is_high_priority(self):
        client = GitHubClient(token="fake-token")
        issues = [_make_issue(1, days_old=40, comments=2, labels=["bug"], updated_days_ago=40)]
        with patch.object(client.session, "get", return_value=_mock_response(issues)):
            results = client.triage_stale_issues("o", "r", stale_days=14)
        assert results[0]["suggested_priority"] == "high"
        assert results[0]["is_stale"] is True

    def test_fresh_bug_is_not_high_priority(self):
        client = GitHubClient(token="fake-token")
        issues = [_make_issue(2, days_old=1, comments=0, labels=["bug"], updated_days_ago=1)]
        with patch.object(client.session, "get", return_value=_mock_response(issues)):
            results = client.triage_stale_issues("o", "r", stale_days=14)
        assert results[0]["suggested_priority"] == "medium"  # urgent label alone -> medium
        assert results[0]["is_stale"] is False

    def test_quiet_unlabeled_issue_is_low_priority(self):
        client = GitHubClient(token="fake-token")
        issues = [_make_issue(3, days_old=60, comments=0, labels=[], updated_days_ago=60)]
        with patch.object(client.session, "get", return_value=_mock_response(issues)):
            results = client.triage_stale_issues("o", "r", stale_days=14)
        assert results[0]["suggested_priority"] == "low"

    def test_busy_stale_discussion_without_label_is_medium(self):
        client = GitHubClient(token="fake-token")
        issues = [_make_issue(4, days_old=30, comments=5, labels=[], updated_days_ago=30)]
        with patch.object(client.session, "get", return_value=_mock_response(issues)):
            results = client.triage_stale_issues("o", "r", stale_days=14)
        assert results[0]["suggested_priority"] == "medium"

    def test_results_sorted_most_urgent_first(self):
        client = GitHubClient(token="fake-token")
        issues = [
            _make_issue(1, days_old=60, comments=0, labels=[], updated_days_ago=60),       # low
            _make_issue(2, days_old=40, comments=2, labels=["critical"], updated_days_ago=40),  # high
            _make_issue(3, days_old=20, comments=4, labels=[], updated_days_ago=20),        # medium
        ]
        with patch.object(client.session, "get", return_value=_mock_response(issues)):
            results = client.triage_stale_issues("o", "r", stale_days=14)
        priorities = [r["suggested_priority"] for r in results]
        assert priorities == ["high", "medium", "low"]

    def test_pull_requests_are_excluded(self):
        client = GitHubClient(token="fake-token")
        issue = _make_issue(1, days_old=20, updated_days_ago=20)
        pr = _make_issue(2, days_old=20, updated_days_ago=20)
        pr["pull_request"] = {"url": "https://api.github.com/..."}
        with patch.object(client.session, "get", return_value=_mock_response([issue, pr])):
            results = client.triage_stale_issues("o", "r")
        assert len(results) == 1
        assert results[0]["number"] == 1


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
