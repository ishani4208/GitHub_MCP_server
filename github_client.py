"""
Thin wrapper around the GitHub REST API.

Keeps all HTTP/auth concerns in one place so server.py can stay focused
on defining MCP tools rather than request plumbing.
"""

import os
from datetime import datetime, timezone
from typing import Any

import requests

GITHUB_API_BASE = "https://api.github.com"


class GitHubClient:
    def __init__(self, token: str | None = None):
        self.token = token or os.environ.get("GITHUB_TOKEN")
        self.session = requests.Session()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self.session.headers.update(headers)

    def _get(self, path: str, params: dict | None = None) -> Any:
        resp = self.session.get(f"{GITHUB_API_BASE}{path}", params=params)
        self._raise_for_status(resp)
        return resp.json()

    def _post(self, path: str, json: dict) -> Any:
        resp = self.session.post(f"{GITHUB_API_BASE}{path}", json=json)
        self._raise_for_status(resp)
        return resp.json()

    @staticmethod
    def _raise_for_status(resp: requests.Response) -> None:
        if resp.status_code == 401:
            raise PermissionError(
                "GitHub rejected the token (401). Check GITHUB_TOKEN is set and valid."
            )
        if resp.status_code == 403 and "rate limit" in resp.text.lower():
            raise RuntimeError("GitHub API rate limit exceeded. Try again later or add a token.")
        if resp.status_code == 404:
            raise FileNotFoundError("Not found on GitHub. Check the owner/repo/number you passed.")
        if not resp.ok:
            raise RuntimeError(f"GitHub API error {resp.status_code}: {resp.text[:300]}")

    # ---- read endpoints -------------------------------------------------

    def list_repos(self, username: str, limit: int = 10) -> list[dict]:
        data = self._get(f"/users/{username}/repos", params={"sort": "updated", "per_page": limit})
        return [
            {
                "name": r["name"],
                "description": r["description"],
                "stars": r["stargazers_count"],
                "forks": r["forks_count"],
                "language": r["language"],
                "updated_at": r["updated_at"],
                "url": r["html_url"],
            }
            for r in data
        ]

    def get_repo_info(self, owner: str, repo: str) -> dict:
        r = self._get(f"/repos/{owner}/{repo}")
        return {
            "name": r["full_name"],
            "description": r["description"],
            "stars": r["stargazers_count"],
            "forks": r["forks_count"],
            "open_issues": r["open_issues_count"],
            "language": r["language"],
            "default_branch": r["default_branch"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "url": r["html_url"],
        }

    def list_issues(self, owner: str, repo: str, state: str = "open", limit: int = 20) -> list[dict]:
        data = self._get(
            f"/repos/{owner}/{repo}/issues",
            params={"state": state, "per_page": limit},
        )
        # GitHub's issues endpoint also returns PRs; filter those out.
        return [self._shape_issue(i) for i in data if "pull_request" not in i]

    def list_pull_requests(self, owner: str, repo: str, state: str = "open", limit: int = 20) -> list[dict]:
        data = self._get(
            f"/repos/{owner}/{repo}/pulls",
            params={"state": state, "per_page": limit},
        )
        return [
            {
                "number": p["number"],
                "title": p["title"],
                "author": p["user"]["login"],
                "state": p["state"],
                "draft": p["draft"],
                "created_at": p["created_at"],
                "updated_at": p["updated_at"],
                "url": p["html_url"],
            }
            for p in data
        ]

    def get_pull_request_summary(self, owner: str, repo: str, pr_number: int) -> dict:
        pr = self._get(f"/repos/{owner}/{repo}/pulls/{pr_number}")
        return {
            "number": pr["number"],
            "title": pr["title"],
            "author": pr["user"]["login"],
            "state": pr["state"],
            "mergeable_state": pr.get("mergeable_state"),
            "additions": pr["additions"],
            "deletions": pr["deletions"],
            "changed_files": pr["changed_files"],
            "commits": pr["commits"],
            "comments": pr["comments"],
            "review_comments": pr["review_comments"],
            "body_excerpt": (pr["body"] or "")[:400],
            "url": pr["html_url"],
        }

    def search_code(self, query: str, limit: int = 10) -> list[dict]:
        data = self._get("/search/code", params={"q": query, "per_page": limit})
        return [
            {
                "name": item["name"],
                "path": item["path"],
                "repo": item["repository"]["full_name"],
                "url": item["html_url"],
            }
            for item in data.get("items", [])
        ]

    def create_issue(self, owner: str, repo: str, title: str, body: str = "") -> dict:
        created = self._post(f"/repos/{owner}/{repo}/issues", json={"title": title, "body": body})
        return {"number": created["number"], "url": created["html_url"], "title": created["title"]}

    # ---- the "smart" tool -------------------------------------------------

    def triage_stale_issues(
        self, owner: str, repo: str, stale_days: int = 14, limit: int = 50
    ) -> list[dict]:
        """
        Fetch open issues and score each by staleness + engagement so an LLM
        can reason about *which* issues actually need attention, instead of
        just listing all of them.
        """
        raw = self._get(
            f"/repos/{owner}/{repo}/issues",
            params={"state": "open", "per_page": limit, "sort": "updated", "direction": "asc"},
        )
        now = datetime.now(timezone.utc)
        results = []
        for issue in raw:
            if "pull_request" in issue:
                continue
            updated_at = datetime.fromisoformat(issue["updated_at"].replace("Z", "+00:00"))
            days_stale = (now - updated_at).days
            comments = issue["comments"]
            labels = [l["name"] for l in issue["labels"]]

            priority = self._score_priority(days_stale, comments, labels, stale_days)

            results.append(
                {
                    "number": issue["number"],
                    "title": issue["title"],
                    "days_since_update": days_stale,
                    "comments": comments,
                    "labels": labels,
                    "is_stale": days_stale >= stale_days,
                    "suggested_priority": priority,
                    "url": issue["html_url"],
                }
            )

        # Most urgent first: high priority, then most stale.
        priority_rank = {"high": 0, "medium": 1, "low": 2}
        results.sort(key=lambda x: (priority_rank[x["suggested_priority"]], -x["days_since_update"]))
        return results

    @staticmethod
    def _score_priority(days_stale: int, comments: int, labels: list[str], stale_days: int) -> str:
        urgent_labels = {"bug", "critical", "security", "urgent", "p0", "p1"}
        has_urgent_label = any(l.lower() in urgent_labels for l in labels)

        if has_urgent_label and days_stale >= stale_days:
            return "high"
        if has_urgent_label or (comments >= 3 and days_stale >= stale_days):
            return "medium"
        return "low"

    @staticmethod
    def _shape_issue(issue: dict) -> dict:
        return {
            "number": issue["number"],
            "title": issue["title"],
            "state": issue["state"],
            "comments": issue["comments"],
            "labels": [l["name"] for l in issue["labels"]],
            "created_at": issue["created_at"],
            "updated_at": issue["updated_at"],
            "url": issue["html_url"],
        }
