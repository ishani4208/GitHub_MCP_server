"""
GitHub MCP Server
==================
Exposes GitHub repo/issue/PR data and actions as MCP tools, so any MCP
client (Claude Desktop, Claude Code, etc.) can let an LLM browse repos,
read issues/PRs, search code, open issues, and triage stale issues by
priority -- all through natural language.

Run with:
    python server.py

Then point an MCP client at this script (see README.md for the
Claude Desktop config snippet).
"""

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from github_client import GitHubClient

load_dotenv()

mcp = FastMCP("github-mcp-server")
client = GitHubClient()


@mcp.tool()
def list_repos(username: str, limit: int = 10) -> list[dict]:
    """
    List a GitHub user's public repositories, most recently updated first.

    Args:
        username: GitHub username to look up.
        limit: Max number of repos to return (default 10).
    """
    return client.list_repos(username, limit)


@mcp.tool()
def get_repo_info(owner: str, repo: str) -> dict:
    """
    Get summary details about a single repository: stars, forks, open
    issue count, primary language, and timestamps.

    Args:
        owner: Repository owner (user or org).
        repo: Repository name.
    """
    return client.get_repo_info(owner, repo)


@mcp.tool()
def list_issues(owner: str, repo: str, state: str = "open", limit: int = 20) -> list[dict]:
    """
    Fetch a raw list of issues for a repository (pull requests are excluded).
    Returns issues in GitHub's default order with no priority scoring or ranking.

    Use this ONLY when the user wants a plain dump of issues — e.g. "show me
    all open issues", "list closed issues", or "how many issues are there".

    Do NOT use this when the user asks about priority, urgency, what to work on
    first, or which issues are being neglected — use triage_stale_issues instead.

    Args:
        owner: Repository owner.
        repo: Repository name.
        state: "open", "closed", or "all" (default "open").
        limit: Max number of issues to return (default 20).
    """
    return client.list_issues(owner, repo, state, limit)


@mcp.tool()
def list_pull_requests(owner: str, repo: str, state: str = "open", limit: int = 20) -> list[dict]:
    """
    List pull requests for a repository.

    Args:
        owner: Repository owner.
        repo: Repository name.
        state: "open", "closed", or "all" (default "open").
        limit: Max number of PRs to return (default 20).
    """
    return client.list_pull_requests(owner, repo, state, limit)


@mcp.tool()
def get_pull_request_summary(owner: str, repo: str, pr_number: int) -> dict:
    """
    Get a detailed summary of a single pull request: size of the diff,
    files changed, comment counts, and a body excerpt -- useful for an
    LLM to assess a PR without pulling the full diff.

    Args:
        owner: Repository owner.
        repo: Repository name.
        pr_number: Pull request number.
    """
    return client.get_pull_request_summary(owner, repo, pr_number)


@mcp.tool()
def search_code(query: str, limit: int = 10) -> list[dict]:
    """
    Search code across GitHub (uses GitHub's code search syntax, e.g.
    "useEffect language:javascript repo:facebook/react").

    Args:
        query: GitHub code search query.
        limit: Max number of results to return (default 10).
    """
    return client.search_code(query, limit)


@mcp.tool()
def create_issue(owner: str, repo: str, title: str, body: str = "") -> dict:
    """
    Create a new issue in a repository. Requires GITHUB_TOKEN to have
    write access to the repo.

    Args:
        owner: Repository owner.
        repo: Repository name.
        title: Issue title.
        body: Issue body/description (optional).
    """
    return client.create_issue(owner, repo, title, body)


@mcp.tool()
def triage_stale_issues(owner: str, repo: str, stale_days: int = 14, limit: int = 50) -> list[dict]:
    """
    Analyze open issues and rank them by urgency — NOT a plain list.
    This is the right tool whenever the user asks about priority, importance,
    what needs attention, what to work on first, or which issues are stale.

    Trigger phrases that should always use this tool:
    "highest priority issues", "what should I look at", "most urgent issues",
    "what's being neglected", "what needs attention", "triage the issues".

    Combines three signals into a high/medium/low priority score:
    - Staleness: how many days since the issue was last updated
    - Engagement: how many comments it has
    - Labels: whether it carries urgent labels (bug/critical/security/p0/p1)
    Returns issues sorted most-urgent-first.

    Do NOT use list_issues for priority questions — it returns raw unranked data.

    Args:
        owner: Repository owner.
        repo: Repository name.
        stale_days: Days of inactivity before an issue counts as stale (default 14).
        limit: Max number of open issues to scan (default 50).
    """
    return client.triage_stale_issues(owner, repo, stale_days, limit)


if __name__ == "__main__":
    mcp.run(transport="stdio")