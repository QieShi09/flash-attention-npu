#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Trusted PR review entrypoint: snapshot preparation, Cursor review, and publication."""

import argparse
import base64
import codecs
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import Counter
from pathlib import Path


AUDIT_CONTEXT = "Trusted PR Security Audit"
AUDIT_MARKER = "<!-- pr-review-agent:audit:v2 head="
CARD_LIMIT = 60_000
FINDING_MARKER = "<!-- pr-review-agent:finding:v1 -->"
REVIEW_SECTION = "### Code Review"
PENDING_LABEL = "🟠 待复核"
RETRY_COMMAND = "/try-review-again"
PUBLISH_FAILED = f"review=incomplete {RETRY_COMMAND}"
API_ERRORS = (OSError, subprocess.SubprocessError, ValueError, RuntimeError)
INCOMPLETE_REASONS = {
    "conflict": "当前 PR 与目标分支存在合并冲突，请解决冲突并推送，系统将自动重新审查。",
    "base_changed": "目标分支或公共祖先已变化，本次审查结果已失效。",
    "base_unknown": "无法确认目标分支更新后的审查范围。",
    "setup": "审查环境准备失败。",
    "timeout": "AI 审查超时。",
    "agent": "审查 Agent 异常退出。",
    "response": "AI 审查结果无法解析或格式不完整。",
    "history": "无法获取历史讨论，本次审查结果未完整发布。",
    "publish": "审查结果未完整发布。",
    "recheck": "历史讨论复核失败。",
    "unknown": "审查未能完成。",
}
INCOMPLETE_MARKER = "<!-- pr-review-agent:incomplete "
SNAPSHOT_BLOCKERS = {"conflict", "base_changed", "base_unknown"}
INLINE_LABEL = re.compile(
    r"^(?:🟠|🔴) \*\*\[(REVIEW|SECURITY|COPYRIGHT)\](?:\[(?:HIGH|MEDIUM|LOW)\])?\*\* "
)
AUDIT_APPROVAL = re.compile(
    r"PR #(\d+) base=([0-9a-f]{40}) (?:security=allow copyright=allow|manually allowed by @(\S+))"
)
AUDIT_RESULT = re.compile(
    r"PR #(\d+) base=[0-9a-f]{40} security=(allow|deny|manual) copyright=(allow|deny|manual)"
)
BOT = "github-actions[bot]"
SHA = re.compile(r"^[0-9a-f]{40}$")
PROMPT = Path(__file__).resolve().parent.parent / ".github" / "prompts" / "pr-review.prompt.md"


class ReviewSkipped(ValueError):
    """The live PR no longer needs this review."""


class ReviewIncomplete(RuntimeError):
    """Only a known reason code may cross from the reviewer to the PR card."""

    def __init__(self, reason, detail=None):
        self.reason = reason
        super().__init__(detail or INCOMPLETE_REASONS[reason])


def gh_json(*args, env=None, payload=None):
    command = ["gh", "api", *args]
    if payload is not None:
        command.extend(["--input", "-"])
    data = json.dumps(payload) if payload is not None else None
    return json.loads(subprocess.check_output(command, text=True, env=env, input=data))


def reviewable_pr(repo, number, env=None):
    pr = gh_json(f"repos/{repo}/pulls/{number}", env=env)
    if pr["state"] == "closed":
        raise ReviewSkipped("PR is closed")
    if pr["state"] != "open":
        raise ValueError("unexpected PR state")
    if pr.get("draft"):
        raise ReviewSkipped("PR is a draft")
    head, base = pr["head"]["sha"], pr["base"]["sha"]
    if head == base and SHA.fullmatch(head):
        raise ReviewSkipped("PR head matches base")
    validate_snapshot({"head_sha": head, "base_sha": base})
    if pr.get("changed_files") == 0:
        raise ReviewSkipped("PR has no changes")
    return pr


def review_blocker(repo, pr, head, base, base_ref, env=None):
    """An advancing base tip only invalidates the diff if its merge base changed."""
    if pr["head"]["sha"] != head:
        raise ReviewSkipped("PR head changed")
    if pr.get("mergeable") is False:
        return "conflict"
    if base_ref and pr["base"]["ref"] != base_ref:
        return "base_changed"
    return base_change_reason(repo, head, base, pr["base"]["sha"], env)


def base_change_reason(repo, head, base, current, env=None):
    """Compare the reviewed diff and the live diff against the same head."""
    if current == base:
        return None

    def merge_base(sha):
        comparison = gh_json(f"repos/{repo}/compare/{sha}...{head}?per_page=1", env=env)
        ancestor = comparison["merge_base_commit"]["sha"]
        if not SHA.fullmatch(ancestor):
            raise ValueError("invalid merge base")
        return ancestor

    try:
        if merge_base(base) != merge_base(current):
            return "base_changed"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"Could not verify merge base: {exc}", file=sys.stderr)
        return "base_unknown"
    return None


def audit_state(security, copyright):
    if "deny" in (security, copyright):
        return "failure"
    if "manual" in (security, copyright):
        return "error"
    if security == copyright == "allow":
        return "success"
    raise ValueError("both audit recommendations are required")


def audit_statuses(repo, number, head):
    """Yield all bot audit statuses for this PR and head, newest first."""
    pages = gh_json("--paginate", "--slurp", f"repos/{repo}/commits/{head}/statuses?per_page=100")
    prefix = f"PR #{number} "
    return (
        status
        for page in pages
        for status in page
        if status["context"] == AUDIT_CONTEXT
        and (status.get("description") or "").startswith(prefix)
        and (status.get("creator") or {}).get("login") == BOT
    )


def latest_audit(repo, number, head):
    return next(audit_statuses(repo, number, head), None)


def recorded_approval(repo, number, head, base):
    status = latest_audit(repo, number, head)
    if not status or status["state"] != "success":
        return None
    match = AUDIT_APPROVAL.fullmatch(status.get("description") or "")
    if not match:
        return None
    # A maintainer's /allow applies to this PR head. Automatic approval covers only its diff.
    if not match[3] and base_change_reason(repo, head, match[2], base):
        return None
    return {"approved_by": match[3]}


def audited_before(repo, number, head, comment_time):
    """A prior result, even INCOMPLETE, counts while a retry is pending."""
    for status in audit_statuses(repo, number, head):
        match = AUDIT_RESULT.fullmatch(status.get("description") or "")
        if (
            match
            and status["state"] == audit_state(match[2], match[3])
            and status["created_at"] < comment_time
        ):
            return True
    return False


def post_audit_status(repo, number, head, base, state, summary):
    description = f"PR #{number} base={base} {summary}"
    gh_json(
        "--method",
        "POST",
        f"repos/{repo}/statuses/{head}",
        "-f",
        f"state={state}",
        "-f",
        f"context={AUDIT_CONTEXT}",
        "-f",
        f"description={description}",
        "-f",
        f"target_url={workflow_url(repo)}",
    )


def workflow_url(repo):
    return f"{os.environ['GITHUB_SERVER_URL']}/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def card_incomplete_reason(body):
    # The trusted publisher writes the state immediately after the head marker.
    state = body.partition("\n")[2].partition("\n")[0]
    if state.startswith(INCOMPLETE_MARKER) and state.endswith(" -->"):
        reason = state.removeprefix(INCOMPLETE_MARKER).removesuffix(" -->")
        return reason if reason in INCOMPLETE_REASONS else None
    # Cards posted before the separate state marker used the Code Review title.
    if f"\n{REVIEW_SECTION} · ⚠️ INCOMPLETE · [Review run](" in body:
        return "unknown"
    return None


def can_retry(repo, pr, comment):
    author = comment["user"]
    if author["type"] != "User":
        return False
    number, head = pr["number"], pr["head"]["sha"]
    card = review_card(bot_comments(repo, number))
    marker = f"{AUDIT_MARKER}{head} -->\n"
    body = card["body"] if card and card["body"].startswith(marker) else ""
    reason = card_incomplete_reason(body)
    if reason == "conflict" and pr.get("mergeable") is not True:
        return False
    # A failed write can leave either a stale incomplete card or no card at all.
    failed_at = card["updated_at"] if reason else ""
    status = latest_audit(repo, number, head)
    if status and status["state"] == "error" and status["description"].endswith(PUBLISH_FAILED):
        failed_at = max(failed_at, status["created_at"])
    if not failed_at or comment["created_at"] <= failed_at:
        return False
    if author["id"] == pr["user"]["id"]:
        return True
    permission = gh_json(f"repos/{repo}/collaborators/{author['login']}/permission")
    return permission["permission"] in {"write", "maintain", "admin"}


def requested_pr(repo, event_name, event):
    if event_name == "pull_request_target":
        request = event.get("pull_request", {})
    elif event_name == "issue_comment":
        request = event["issue"]
        if (
            event["action"] != "created"
            or not request.get("pull_request")
            or event["comment"]["body"] != RETRY_COMMAND
        ):
            return None
    else:
        raise ValueError(f"unsupported event: {event_name}")
    if request.get("number") is None or request.get("draft"):
        return None
    pr = reviewable_pr(repo, request["number"])
    if event_name == "issue_comment" and not can_retry(repo, pr, event["comment"]):
        return None
    return pr


def workflow_outputs(**values):
    if os.environ.get("GITHUB_OUTPUT"):
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
            for key, value in values.items():
                stream.write(f"{key}={value}\n")


def prepare_main():
    repo = os.environ["GITHUB_REPOSITORY"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    try:
        pr = requested_pr(repo, os.environ["GITHUB_EVENT_NAME"], event)
    except ReviewSkipped as exc:
        print(f"Skipping review: {exc}")
        pr = None
    values = {"should_run": "false"}
    if pr is not None:
        number = pr["number"]
        head, base = pr["head"]["sha"], pr["base"]["sha"]
        conflict = pr.get("mergeable") is False
        required = conflict or recorded_approval(repo, number, head, base) is None
        if required and not conflict:
            post_audit_status(
                repo, number, head, base, "pending", "Checking security and copyright"
            )
        values = {
            "should_run": "false" if conflict else "true",
            "incomplete": "conflict" if conflict else "",
            "pr_number": str(number),
            "head_sha": head,
            "base_sha": base,
            "base_ref": pr["base"]["ref"],
            "audit_required": "true" if required else "false",
        }

    workflow_outputs(**values)
    print("Review event prepared: " + json.dumps(values, ensure_ascii=False))


def progress(message, started):
    elapsed = time.monotonic() - started
    print(f"{elapsed:6.1f}s  {message}", file=sys.stderr, flush=True)


def clean_terminal_text(value):
    value = codecs.decode(value, "unicode_escape") if "\\x1b" in value else value
    return "".join(
        char for char in value if char in "\n\r\t" or ord(char) >= 32 and ord(char) != 127
    )


def shell_command_summary(command, checkout):
    if not isinstance(command, str):
        return "shell inspection"
    command = command.replace(str(checkout), ".")
    command = re.sub(
        r"(?i)(CURSOR_API_KEY|GITHUB_TOKEN|GH_TOKEN|API_KEY|PASSWORD)(\s*=\s*)\S+",
        r"\1\2[redacted]",
        command,
    )
    command = re.sub(r"^\s*cd\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s*&&\s*", "", command)
    command = " ".join(clean_terminal_text(command).split())
    return command[:180] + ("…" if len(command) > 180 else "")


def run(command, *, cwd=None, env=None, text=True):
    return subprocess.run(
        command, cwd=cwd, env=env, text=text, check=True, capture_output=True
    ).stdout


def snapshot_from_github(number, env, expected):
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GITHUB_REPOSITORY must be OWNER/REPO")
    data = reviewable_pr(repository, number, env)
    # Keep the original snapshot for the model and result validator, even if
    # the target tip has advanced without changing the PR's merge base.
    snapshot = {
        "repository": repository,
        "number": number,
        "head_sha": data["head"]["sha"],
        "base_sha": data["base"]["sha"],
        "base_ref": data["base"]["ref"],
    }
    for key in ("head_sha", "base_sha", "base_ref"):
        if expected.get(key) is not None:
            snapshot[key] = expected[key]
    validate_snapshot(snapshot)
    reason = review_blocker(
        repository, data, snapshot["head_sha"], snapshot["base_sha"], snapshot["base_ref"], env
    )
    if reason:
        raise ReviewIncomplete(reason)
    return snapshot


def diff_from_github(snapshot, env):
    return run(
        [
            "gh",
            "api",
            "-H",
            "Accept: application/vnd.github.v3.diff",
            f"repos/{snapshot['repository']}/pulls/{snapshot['number']}",
        ],
        env=env,
    )


def validate_snapshot(snapshot):
    for key in ("head_sha", "base_sha"):
        if not isinstance(snapshot.get(key), str) or not SHA.fullmatch(snapshot[key]):
            raise ValueError(f"invalid {key}")
    if snapshot["head_sha"] == snapshot["base_sha"]:
        raise ValueError("head and base SHAs must differ")


def added_lines(diff):
    lines = set()
    path = None
    new_line = None
    for row in diff.split("\n"):
        if row.startswith("diff --git "):
            path = new_line = None
        elif new_line is None and row.startswith("+++ b/"):
            path = row[6:].rstrip("\t")
        elif row.startswith("@@ "):
            match = re.search(r"\+(\d+)(?:,\d+)? @@", row)
            new_line = int(match.group(1)) if match else None
        elif new_line is not None and row.startswith("+"):
            if path is not None:
                lines.add((path, new_line))
            new_line += 1
        elif new_line is not None and row.startswith(" "):
            new_line += 1
    return lines


def bot_comments(repo, number, env=None):
    pages = gh_json(
        "--paginate", "--slurp", f"repos/{repo}/issues/{number}/comments?per_page=100", env=env
    )
    return [c for page in pages for c in page if (c.get("user") or {}).get("login") == BOT]


def review_card(comments):
    return next((c for c in comments if c["body"].startswith(AUDIT_MARKER)), None)


def discussion_history(comments, threads):
    card = (review_card(comments) or {}).get("body", "")

    def marked_ids(state):
        markers = re.findall(rf"^<!-- pr-review-agent:{state} (.+) -->$", card, re.MULTILINE)
        ids = set()
        for marker in markers:
            if marker.startswith("z:"):
                marker = zlib.decompress(base64.b64decode(marker[2:])).decode()
            ids.update(marker.split())
        return ids

    fixed = marked_ids("fixed")
    # Keep duplicates hidden on cards created by the old publisher.
    superseded = marked_ids("superseded")
    history = [item for item in threads if item["id"] not in superseded]
    for comment in comments:
        if not comment["body"].startswith(FINDING_MARKER):
            continue
        body = comment["body"][len(FINDING_MARKER) :].strip()
        label = INLINE_LABEL.match(body)
        if not label:
            continue
        body = body[label.end() :]
        location = re.match(r"(`[^`]+`(?:, `[^`]+`)*) ", body)
        paths = re.findall(r"`([^`]+)`", location[1]) if location else []
        history.append(
            {
                "id": str(comment["id"]),
                "category": label[1].lower(),
                "body": body[location.end() :] if location else body,
                "url": comment["html_url"],
                **path_fields(paths),
            }
        )
    # Older cards recorded AI resolutions only in their visible discussion links.
    if not fixed:
        resolved = {
            line.rstrip().rpartition("[查看讨论](")[2].removesuffix(")")
            for line in card.splitlines()
            if line.startswith(("- AI 复核通过 · ", "✅ AI 复核通过 · "))
        }
        fixed = {
            item["id"]
            for item in history
            if item["url"] in resolved or item.get("review_url") in resolved
        }
    for item in history:
        item["ai_resolved"] = item["id"] in fixed
    return history, superseded


def previous_inline_comments(snapshot, env=None):
    query = """
    query($owner: String!, $name: String!, $number: Int!, $endCursor: String) {
      repository(owner: $owner, name: $name) {
        pullRequest(number: $number) {
          reviewThreads(first: 100, after: $endCursor) {
            pageInfo { hasNextPage endCursor }
            nodes {
              isResolved isOutdated path line originalLine
              comments(first: 1) {
                nodes { id url pullRequestReview { url } author { ... on Bot { login } } isMinimized body }
              }
            }
          }
        }
      }
    }
    """
    owner, name = snapshot["repository"].split("/")
    previous = []
    try:
        pages = gh_json(
            "graphql",
            "--paginate",
            "--slurp",
            "-f",
            f"query={query}",
            "-f",
            f"owner={owner}",
            "-f",
            f"name={name}",
            "-F",
            f"number={snapshot['number']}",
            env=env,
        )
        if not pages or any(page.get("errors") for page in pages):
            raise ValueError("incomplete review threads")
        for page in pages:
            threads = page["data"]["repository"]["pullRequest"]["reviewThreads"]
            for thread in threads["nodes"]:
                for comment in thread["comments"]["nodes"]:
                    author = comment["author"] or {}
                    label = INLINE_LABEL.match(comment["body"])
                    if (
                        author.get("login") in {"github-actions", "github-actions[bot]"}
                        and not comment["isMinimized"]
                        and label
                    ):
                        previous.append(
                            {
                                "id": comment["id"],
                                "url": comment["url"],
                                "review_url": (comment.get("pullRequestReview") or {}).get("url"),
                                "collapsed": thread["isResolved"],
                                "path": thread["path"],
                                "line": thread["line"] or thread["originalLine"],
                                "outdated": thread["isOutdated"] or not thread["line"],
                                "category": label[1].lower(),
                                "body": comment["body"][label.end() :],
                            }
                        )
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        # History is optional. Its absence must never suppress the current review.
        print("[pr-review] prior threads unavailable; reviewing without history", file=sys.stderr)
        return None
    # A shared review anchor cannot distinguish multiple threads in older batch reviews.
    counts = Counter(item["review_url"] for item in previous)
    for item in previous:
        if not item["review_url"] or counts[item["review_url"]] > 1:
            item.pop("review_url")
    return previous


def parse_answer(text):
    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON field")
        return obj

    text = text.strip().lstrip("\ufeff").strip()
    if not text:
        raise ValueError("empty Agent response")
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in Agent response ({len(text)} characters)")

    # Cursor can include progress prose and Markdown fences around the final object.
    # Decode once, never search inside a malformed answer for a usable sub-object.
    decoder = json.JSONDecoder(object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    answer, end = decoder.raw_decode(text, start)
    if any(char in text[:start] or char in text[end:] for char in "{}[]"):
        raise ValueError("expected exactly one top-level JSON object in Agent response")
    return answer


def validate_result(result, snapshot, audit_required, diff):
    if (
        type(result.get("schema_version")) is not int
        or result["schema_version"] != 2
        or result.get("audit_required") is not audit_required
    ):
        raise ValueError("schema_version or audit_required mismatch")
    pr = result.get("pr")
    if not isinstance(pr, dict) or pr.get("repository", snapshot.get("repository")) != snapshot.get(
        "repository"
    ):
        raise ValueError("PR repository mismatch")
    for key in ("number", "head_sha", "base_sha", "base_ref"):
        if pr.get(key) != snapshot.get(key) or type(pr.get(key)) is not type(snapshot.get(key)):
            raise ValueError(f"PR snapshot mismatch: {key}")
    validate_audits(result, audit_required)
    result.pop("followup", None)

    review = result.get("review")
    if not isinstance(review, dict):
        review = result["review"] = {}
    valid_lines = added_lines(diff)
    for name in ("security_audit", "copyright_audit"):
        for item in result[name]["evidence"]:
            if (item.get("path"), item.get("line")) not in valid_lines:
                item["line"] = None

    review["incomplete"] = False
    for name in ("inline_comments", "cross_cutting"):
        entries = review.get(name)
        review[name] = []
        if not isinstance(entries, list):
            review["incomplete"] = True
            continue
        for item in entries:
            if not isinstance(item, dict) or item.get("severity") not in ("high", "medium", "low"):
                review["incomplete"] = True
                continue
            if name == "inline_comments":
                if (
                    item.get("category") != "review"
                    or not isinstance(item.get("body"), str)
                    or not item["body"].strip()
                ):
                    review["incomplete"] = True
                    continue
                item.pop("related_paths", None)
                path, line = item.get("path"), item.get("line")
                if not isinstance(path, str):
                    item["path"] = path = None
                if (
                    type(line) is not int
                    or item.get("side") != "RIGHT"
                    or (path, line) not in valid_lines
                ):
                    item["line"] = None
            elif (
                not isinstance(item.get("title"), str)
                or not isinstance(item.get("detail"), str)
                or not item["detail"].strip()
                or not isinstance(item.get("related_paths"), list)
                or any(not isinstance(p, str) or not p.strip() for p in item["related_paths"])
            ):
                review["incomplete"] = True
                continue
            review[name].append(item)


def validate_audits(result, required):
    """Check both recommendations before the trusted publisher computes the status."""
    for name in ("security_audit", "copyright_audit"):
        audit = result.get(name)
        if not isinstance(audit, dict):
            raise ValueError(f"missing {name}")
        if not required:
            if (
                audit.get("status") != "skipped"
                or audit.get("recommendation") is not None
                or audit.get("rationale") is not None
                or audit.get("evidence") != []
            ):
                raise ValueError(f"{name} should have been skipped")
            continue
        decision = audit.get("recommendation")
        evidence = audit.get("evidence")
        if (
            audit.get("status") != "completed"
            or decision not in ("allow", "deny", "manual")
            or not isinstance(audit.get("rationale"), str)
            or not audit["rationale"].strip()
            or not isinstance(evidence, list)
            or (decision == "deny" and not evidence)
        ):
            raise ValueError(f"invalid required {name}")
        for item in evidence:
            if (
                not isinstance(item, dict)
                or (item.get("path") is not None and not isinstance(item["path"], str))
                or (decision == "deny" and not (item.get("path") or "").strip())
                or not isinstance(item.get("note"), str)
                or not item["note"].strip()
            ):
                raise ValueError(f"invalid {name} evidence")
            if type(item.get("line")) is not int or item["line"] < 1:
                item["line"] = None
        if name == "security_audit":
            if not isinstance(audit.get("entry_bypass_found"), bool) or not isinstance(
                audit.get("residual_risks"), list
            ):
                raise ValueError("invalid security audit bypass flag or residual risks")
            if decision == "allow" and audit["entry_bypass_found"]:
                raise ValueError("security check cannot allow a confirmed bypass")
        elif decision == "allow" and evidence:
            raise ValueError("copyright check cannot allow reported violations")


def run_cursor(command, checkout, cursor_env, cursor_log_path, started, timeout):
    with cursor_log_path.open("w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=checkout,
            env=cursor_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        timed_out = threading.Event()

        def kill_agent(expired=False):
            # A child can keep the stream open after the CLI exits.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            if expired:
                timed_out.set()

        launched = time.monotonic()
        last_output = None
        last_event = None
        timer = threading.Timer(timeout, kill_agent, kwargs={"expired": True})
        timer.start()
        try:
            workflow_outputs(agent_started="true")
            output_parts = []
            final_result = None
            final_assistant = None
            active_tools = {}
            next_progress_chars = 4000
            assert process.stdout is not None
            for line in process.stdout:
                last_output = time.monotonic()
                last_event = "output"
                log_file.write(line if line.endswith("\n") else line + "\n")
                log_file.flush()
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    cleaned = clean_terminal_text(line).strip()
                    if cleaned:
                        progress(f"Agent           {cleaned[:120]}", started)
                    continue
                if not isinstance(event, dict):
                    cleaned = clean_terminal_text(line).strip()
                    if cleaned:
                        progress(f"Agent           {cleaned[:120]}", started)
                    continue
                event_type = event.get("type")
                subtype = event.get("subtype", "")
                if event_type in ("system", "tool_call", "assistant", "result"):
                    last_event = event_type
                    if subtype in ("init", "started", "completed", "success", "error"):
                        last_event += f"/{subtype}"
                if event_type == "system" and subtype == "init":
                    progress(
                        f"Agent           initialized · model {event.get('model', 'unknown')}",
                        started,
                    )
                elif event_type == "tool_call":
                    tool_call = event.get("tool_call", {})
                    call_type = next((key for key in tool_call if key.endswith("ToolCall")), None)
                    details = tool_call.get(call_type, {}) if call_type else {}
                    args_info = details.get("args", {})
                    tool_id = event.get("toolCallId") or event.get("call_id")
                    if subtype == "completed":
                        started_tool = active_tools.pop(tool_id, None)
                        if started_tool and call_type == "shellToolCall":
                            summary, tool_started = started_tool
                            elapsed = time.monotonic() - tool_started
                            progress(
                                f"Agent shell     finished · {elapsed:.1f}s · {summary}", started
                            )
                        continue
                    if subtype != "started":
                        continue
                    target = args_info.get("path") or ""
                    if target.startswith(str(checkout)):
                        target = "." + target[len(str(checkout)) :]
                    if call_type == "readToolCall":
                        progress(f"Agent           reading {target or 'file'}", started)
                    elif call_type in {"globToolCall", "grepToolCall"}:
                        progress("Agent           searching relevant files", started)
                    elif call_type == "shellToolCall":
                        summary = shell_command_summary(args_info.get("command"), checkout)
                        active_tools[tool_id] = (summary, time.monotonic())
                        progress(f"Agent shell     {summary}", started)
                    else:
                        progress("Agent           inspecting relevant context", started)
                elif event_type == "assistant":
                    message = event.get("message", {})
                    if not isinstance(message, dict) or not isinstance(
                        message.get("content"), list
                    ):
                        continue
                    message_text = "".join(
                        block.get("text", "")
                        for block in message["content"]
                        if isinstance(block, dict) and isinstance(block.get("text"), str)
                    )
                    output_parts.append(message_text)
                    if "timestamp_ms" not in event and message_text:
                        final_assistant = message_text
                    total_chars = sum(map(len, output_parts))
                    if total_chars >= next_progress_chars:
                        progress("Agent           still analyzing the snapshot", started)
                        next_progress_chars += 4000
                elif event_type == "result":
                    if event.get("is_error") or event.get("subtype", "success") != "success":
                        raise RuntimeError("Agent returned an error")
                    final_result = event.get("result")
                    progress(
                        f"Agent           response ready · {event.get('duration_ms', 'unknown')} ms",
                        started,
                    )
            return_code = process.wait()
        finally:
            timer.cancel()
            timer.join()
            if process.poll() is None:
                kill_agent()
                process.wait()
            process.stdout.close()
        if timed_out.is_set() or return_code != 0:
            now = time.monotonic()
            if timed_out.is_set():
                reason = f"Cursor timed out after {timeout}s"
            elif return_code < 0:
                reason = (
                    f"Cursor terminated by signal {-return_code} ({signal.strsignal(-return_code)})"
                )
            else:
                reason = f"Cursor exited {return_code}"
            activity = "no output received"
            if last_output is not None:
                activity = f"last event: {last_event}, idle {now - last_output:.1f}s"
            message = f"{reason} (elapsed {now - launched:.1f}s, {activity})"
            log_file.write(json.dumps({"type": "pr_review_error", "message": message}) + "\n")
            raise ReviewIncomplete(
                "timeout" if timed_out.is_set() else "agent", f"{message}; see {cursor_log_path}"
            )
    if isinstance(final_result, str) and final_result.strip():
        return final_result
    return final_assistant or "".join(output_parts)


def check_followup(answer, current, opened):
    if set(answer) != {"matches", "fixed"} or not all(isinstance(v, list) for v in answer.values()):
        raise ValueError("expected matches and fixed arrays")

    def entry(items, number):
        if type(number) is not int or not 1 <= number <= len(items):
            raise ValueError("unknown finding number")
        return items[number - 1]

    matches = {}
    for pair in answer["matches"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid discussion match")
        new, old = pair
        item = entry(current, new)
        prior = entry(opened, old)
        if (
            prior["id"] in matches
            or new in matches.values()
            or item["category"] != prior["category"]
            or not same_location(item, prior)
        ):
            raise ValueError("conflicting discussion match")
        matches[prior["id"]] = new
    fixed = {entry(opened, number)["id"] for number in answer["fixed"]}
    if len(fixed) != len(answer["fixed"]) or fixed.intersection(matches):
        raise ValueError("conflicting discussion resolutions")
    return {"matches": matches, "fixed": sorted(fixed)}


def recheck_discussions(snapshot, result, checkout, env, ask):
    try:
        comments = bot_comments(snapshot["repository"], snapshot["number"], env)
        threads = previous_inline_comments(snapshot, env)
        if threads is None:
            raise ValueError("could not load discussion history")
        history, _ = discussion_history(comments, threads)
    except Exception as exc:
        raise ReviewIncomplete("history", str(exc)) from exc
    opened = [item for item in history if not item["ai_resolved"]]
    if not opened:
        return {}

    def numbered(items):
        fields = ("category", "path", "related_paths", "line", "outdated", "body")
        return [
            {"number": i, **{k: item[k] for k in fields if k in item}}
            for i, item in enumerate(items, 1)
        ]

    current = list(findings(result))
    print(
        f"[pr-review] rechecking {len(opened)} prior discussions against {len(current)} findings",
        file=sys.stderr,
    )
    context = {"pr": snapshot, "current": numbered(current), "open": numbered(opened)}
    (checkout / ".review-snapshot.json").write_text(json.dumps(context, ensure_ascii=False))
    answer = parse_answer(ask())
    return check_followup(answer, current, opened)


def prepare_review_workspace(checkout):
    """Keep PR-supplied agent rules in the diff, outside the active configuration."""
    rules = {".cursor", ".cursorrules", ".agents", ".claude", "AGENTS.md", "CLAUDE.md"}
    for root, directories, files in os.walk(checkout):
        if ".git" in directories:
            directories.remove(".git")
        reserved = rules
        if Path(root) == checkout:
            reserved = rules | {".review.diff", ".review-snapshot.json"}
        for name in reserved.intersection(directories + files):
            path = Path(root) / name
            if name in directories:
                directories.remove(name)
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)
    (checkout / ".cursor").mkdir()


def review_main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pr", type=int)
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--source-repo", help="Local Git repository for a snapshot fixture")
    parser.add_argument("--audit-required", choices=("true", "false"), default="true")
    parser.add_argument("--model", help="Cursor model name; omit to use Cursor's default")
    parser.add_argument("--expected-head-sha")
    parser.add_argument("--expected-base-sha")
    parser.add_argument("--skills-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.pr is not None and args.pr < 1:
        parser.error("--pr must be positive")
    if args.snapshot and not args.source_repo:
        parser.error("--source-repo is required with --snapshot")
    if (args.output_dir / "review_result.json").exists():
        parser.error(
            "output directory already contains review_result.json; use a fresh run directory"
        )

    cursor_key = os.environ.get("CURSOR_API_KEY")
    if not cursor_key:
        parser.error("CURSOR_API_KEY is required")
    safe_env = os.environ.copy()
    safe_env.pop("CURSOR_API_KEY", None)
    audit_required = args.audit_required == "true"
    expected = {
        "head_sha": args.expected_head_sha,
        "base_sha": args.expected_base_sha,
        "base_ref": os.environ.get("PR_REVIEW_BASE_REF"),
    }
    if args.pr is not None:
        progress(f"Fetching PR #{args.pr} metadata and diff from GitHub API", started)
        snapshot = snapshot_from_github(args.pr, safe_env, expected)
        source_repo = f"https://github.com/{snapshot['repository']}.git"
    else:
        snapshot = json.loads(args.snapshot.read_text())
        source_repo = args.source_repo
        validate_snapshot(snapshot)
        for name in ("head_sha", "base_sha"):
            if expected[name] is not None and snapshot[name] != expected[name]:
                raise ValueError(f"PR {name} changed after the workflow snapshot was fixed")
    diff = diff_from_github(snapshot, safe_env) if args.pr is not None else None
    progress(
        f"Snapshot fixed   head {snapshot['head_sha'][:12]} · base {snapshot['base_sha'][:12]} · audit {audit_required}",
        started,
    )

    with tempfile.TemporaryDirectory(prefix="pr-review-") as temporary:
        checkout = Path(temporary) / "source"
        progress("Git             preparing temporary checkout", started)
        run(
            ["git", "clone", "--no-checkout", "--filter=blob:none", source_repo, str(checkout)],
            env=safe_env,
        )
        if args.pr is not None:
            progress("Git             fetching PR head and verifying SHA", started)
            run(["git", "fetch", "origin", f"refs/pull/{args.pr}/head"], cwd=checkout, env=safe_env)
            if (
                run(["git", "rev-parse", "FETCH_HEAD"], cwd=checkout, env=safe_env).strip()
                != snapshot["head_sha"]
            ):
                snapshot_from_github(args.pr, safe_env, snapshot)
                raise ValueError("fetched PR head does not match the workflow snapshot")
        for sha in (snapshot["base_sha"], snapshot["head_sha"]):
            progress(f"Git             checking commit {sha[:12]}", started)
            run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=checkout, env=safe_env)
        progress("Git             checking out fixed head and preparing diff", started)
        run(
            ["git", "-c", "core.hooksPath=/dev/null", "checkout", "--detach", snapshot["head_sha"]],
            cwd=checkout,
            env=safe_env,
        )
        if diff is None:
            merge_base = run(
                ["git", "merge-base", snapshot["base_sha"], snapshot["head_sha"]],
                cwd=checkout,
                env=safe_env,
            ).strip()
            if not SHA.fullmatch(merge_base):
                raise ValueError(f"invalid merge-base: {merge_base!r}")
            diff = run(
                ["git", "diff", "--no-ext-diff", merge_base, snapshot["head_sha"]],
                cwd=checkout,
                env=safe_env,
            )
        if not diff.strip() or not diff.startswith("diff --git "):
            raise ValueError("empty or invalid diff")
        prepare_review_workspace(checkout)
        context = {"pr": snapshot, "audit_required": audit_required}
        (checkout / ".review-snapshot.json").write_text(json.dumps(context, indent=2))
        (checkout / ".review.diff").write_text(diff)
        project_cursor_config = checkout / ".cursor"
        installed_skills = []
        if args.skills_dir:
            if not args.skills_dir.is_dir():
                raise ValueError(f"skills directory does not exist: {args.skills_dir}")
            skills_source = args.skills_dir.resolve(strict=True)
            for root, directories, files in os.walk(skills_source, followlinks=False):
                for name in (*directories, *files):
                    candidate = Path(root) / name
                    if not candidate.is_symlink():
                        continue
                    target = candidate.resolve(strict=True)
                    if not target.is_relative_to(skills_source) or target in candidate.parents:
                        raise ValueError(f"invalid skill symlink: {candidate} -> {target}")
            skills_root = project_cursor_config / "skills" / "cannbot"
            # Copy parents first. Nested skills are already present in the copied tree.
            for skill_parent in sorted(path.parent for path in skills_source.rglob("SKILL.md")):
                relative_parent = skill_parent.relative_to(skills_source)
                destination = skills_root / relative_parent
                if not destination.exists():
                    shutil.copytree(skill_parent, destination)
                installed_skills.append((relative_parent / "SKILL.md").as_posix())
            if not installed_skills:
                raise ValueError(f"no SKILL.md files found in {args.skills_dir}")
            progress(
                f"Skills          installed CANNBot commit from {args.skills_dir} · {len(installed_skills)} skills",
                started,
            )
        cursor_permissions = {
            "permissions": {
                "allow": ["Read(**)"],
                "deny": ["Write(**)", "Shell(*)", "WebFetch(*)", "Mcp(*:*)"],
            }
        }
        (project_cursor_config / "cli.json").write_text(json.dumps(cursor_permissions, indent=2))
        primary, recheck_prompt = PROMPT.read_text().split("\n---\n", 1)
        instruction = (
            primary
            + "\n\nReview this fixed snapshot. Read .review-snapshot.json and .review.diff first. "
            "Use this checkout only for necessary read-only context. Do not use shell, web, or MCP tools. "
            "Return the JSON to stdout.\n"
        )
        cursor_env = safe_env.copy()
        cursor_env.pop("GH_TOKEN", None)
        cursor_env.pop("GITHUB_TOKEN", None)
        cursor_env["CURSOR_API_KEY"] = cursor_key
        cursor_home = Path(temporary) / "cursor-home"
        (cursor_home / ".cursor").mkdir(parents=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if installed_skills:
            (args.output_dir / "skills-installed.txt").write_text(
                "\n".join(installed_skills) + "\n"
            )
        cursor_cli_config = {
            "version": 1,
            "editor": {"vimMode": False},
            **cursor_permissions,
            "sandbox": {
                "readBoundary": "workspace",
            },
        }
        (cursor_home / ".cursor" / "cli-config.json").write_text(
            json.dumps(cursor_cli_config, indent=2)
        )
        cursor_env["HOME"] = str(cursor_home)
        model_label = args.model or "default"
        progress(
            f"Agent           starting read-only review · shell/web/MCP/write denied · model {model_label}",
            started,
        )
        command = [
            "agent",
            "-p",
            "--trust",
            "--mode=ask",
            "--output-format",
            "stream-json",
            "--stream-partial-output",
        ]
        if args.model:
            command.extend(["--model", args.model])

        def ask(prompt, name, timeout):
            progress(f"Agent           {name} · model {model_label}", started)
            return run_cursor(
                [*command, prompt],
                checkout,
                cursor_env,
                args.output_dir / f"{name}.log.txt",
                started,
                timeout,
            )

        try:
            cursor_output = ask(instruction, "cursor", 600)
        except ReviewIncomplete:
            raise
        except OSError as exc:
            raise ReviewIncomplete("setup", str(exc)) from exc
        except (RuntimeError, subprocess.SubprocessError) as exc:
            raise ReviewIncomplete("agent", str(exc)) from exc
        (args.output_dir / "review_result.raw.txt").write_text(cursor_output)
        progress("Validator       parsing and checking response", started)
        try:
            result = parse_answer(cursor_output)
            validate_result(result, snapshot, audit_required, diff)
        except (ValueError, KeyError, TypeError) as exc:
            raise ReviewIncomplete("response", str(exc)) from exc
        if args.pr is not None:
            try:
                result["followup"] = recheck_discussions(
                    snapshot,
                    result,
                    checkout,
                    safe_env,
                    lambda: ask(recheck_prompt, "recheck", 120),
                )
            except Exception as exc:
                # A failed optional recheck must never discard the validated audits or findings.
                progress(f"Recheck         incomplete ({type(exc).__name__}: {exc})", started)
                history_failed = isinstance(exc, ReviewIncomplete) and exc.reason == "history"
                result["followup"] = {"incomplete": "history" if history_failed else "recheck"}
            progress("GitHub          rechecking PR snapshot for updates", started)
            snapshot_from_github(args.pr, safe_env, snapshot)
        (args.output_dir / "review_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        (args.output_dir / "snapshot.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
        )
        progress(
            f"Complete        validated result saved · {args.output_dir / 'review_result.json'}",
            started,
        )


def check_current_pr(repo, number, head, base, base_ref):
    current = reviewable_pr(repo, number)
    return current["base"]["sha"], review_blocker(repo, current, head, base, base_ref)


def update_comment(repo, number, existing, body):
    if existing and existing["body"] == body:
        return existing["html_url"]
    if existing:
        method, path = "PATCH", f"issues/comments/{existing['id']}"
    else:
        method, path = "POST", f"issues/{number}/comments"
    comment = gh_json("--method", method, f"repos/{repo}/{path}", payload={"body": body})
    return comment["html_url"]


def post_inline(repo, number, head, item, body):
    """Publish one discussion so a rejected location cannot discard other findings."""
    payload = {
        "commit_id": head,
        "path": item["path"],
        "line": item["line"],
        "side": "RIGHT",
        "body": body,
    }
    response = subprocess.run(
        ["gh", "api", "--method", "POST", "--input", "-", f"repos/{repo}/pulls/{number}/comments"],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
    )
    if response.returncode and "HTTP 422" in response.stderr:
        print("[pr-review] inline comment rejected, using the PR discussion", file=sys.stderr)
        return None
    response.check_returncode()
    comment = json.loads(response.stdout)
    url = comment["html_url"]
    # The review starts above the code excerpt. The comment anchor scrolls past it.
    review_id = comment.get("pull_request_review_id")
    if type(review_id) is int and review_id > 0:
        return f"{url.partition('#')[0]}#pullrequestreview-{review_id}"
    return url


def path_fields(paths):
    paths = sorted(set(paths))
    if len(paths) > 1:
        return {"path": None, "related_paths": paths}
    return {"path": paths[0] if paths else None}


def finding_paths(item):
    if item.get("path"):
        return (item["path"],)
    return tuple(item.get("related_paths", ()))


def same_location(item, old):
    paths, previous = finding_paths(item), finding_paths(old)
    if paths == previous:
        return True
    # Legacy cross-file comments omitted their paths. Only reuse an exact text match.
    return len(paths) > 1 and not previous and item["body"].strip() == old["body"].strip()


def raw_findings(result):
    for category in ("security", "copyright"):
        check = result[f"{category}_audit"]
        if check.get("recommendation") in ("deny", "manual"):
            for item in check["evidence"] or [{"note": check["rationale"]}]:
                yield {
                    "category": category,
                    "path": item.get("path"),
                    "line": item.get("line"),
                    "body": item["note"],
                }
    yield from result["review"]["inline_comments"]
    for item in result["review"]["cross_cutting"]:
        title = f"**{item['title']}** — " if item["title"] else ""
        yield {
            "category": "review",
            "severity": item["severity"],
            **path_fields(item["related_paths"]),
            "body": title + item["detail"],
        }


def findings(result):
    # Recheck and publication must assign the same number to each distinct finding.
    seen = set()
    for item in raw_findings(result):
        key = (item["category"], finding_paths(item), item.get("line"), item["body"].strip())
        if key not in seen:
            seen.add(key)
            yield item


def discussion_url(item):
    # GitHub expands a collapsed thread only at the comment anchor.
    # Open threads link above the code excerpt when the review is unambiguous.
    return item["url"] if item.get("collapsed") else item.get("review_url", item["url"])


def discussion_location(item, *, show_line=True):
    paths = [" ".join(path.split()).replace("`", "") for path in finding_paths(item)]
    line = f":{item['line']}" if show_line and item.get("line") and not item.get("outdated") else ""
    return ", ".join(f"`{path}{line}`" for path in paths) + " " if paths else ""


def discussion_link(item, url):
    return f"{discussion_location(item)}[查看讨论]({url})"


def discussion_rows(label, entries):
    def order(entry):
        item, url = entry
        paths = finding_paths(item)
        return not paths, paths, item.get("line") or 0, url

    return [f"{label} · {discussion_link(*entry)}" for entry in sorted(entries, key=order)]


def matching_discussion(previous, item, index, matches):
    same_line = fallback = legacy = None
    for old in previous:
        if (
            old["ai_resolved"]
            or old["category"] != item["category"]
            or not same_location(item, old)
        ):
            continue
        assigned = matches.get(old["id"])
        if assigned is not None:
            if assigned == index:
                return old
            continue
        if old["body"].strip() != item["body"].strip() or (
            "line" in old and old["line"] != item.get("line") and not old["outdated"]
        ):
            continue
        if item.get("related_paths") and not finding_paths(old):
            legacy = old
        elif "line" in old and not old["outdated"]:
            same_line = old
        else:
            fallback = old
    return same_line or fallback or legacy


def publish_findings(repo, number, head, result, comments, cached_checks):
    # Re-read GitHub after the model run. Only GitHub supplies discussion URLs.
    threads = previous_inline_comments({"repository": repo, "number": number})
    followup = result.get("followup", {})
    incomplete = None
    if threads is None or followup.get("incomplete") == "history":
        incomplete = "history"
    elif result["review"].get("incomplete"):
        incomplete = "response"
    elif followup.get("incomplete"):
        incomplete = "recheck"
    links = {
        "security": [],
        "copyright": [],
        "review": [],
        "resolved": [],
        "fixed_ids": [],
        "incomplete": incomplete,
    }
    if incomplete == "history":
        # Retry with complete history before posting potentially duplicate comments.
        links["retained"] = retained_discussions(review_card(comments), cached_checks)
        return links
    previous, links["superseded_ids"] = discussion_history(comments, threads)
    # Reserve explicit pairs before text fallback can claim an outdated thread.
    matches = dict(followup.get("matches", {}))
    active_urls = set()
    for index, item in enumerate(findings(result), 1):
        category, path, line = item["category"], item.get("path"), item.get("line")
        label = (
            "🟠 **[REVIEW][{}]**".format(item["severity"].upper())
            if category == "review"
            else f"🔴 **[{category.upper()}]**"
        )
        body = f"{label} {item['body'].strip()}"
        match = matching_discussion(previous, item, index, matches)
        if match:
            url = discussion_url(match)
            matches[match["id"]] = index
        else:
            url = post_inline(repo, number, head, item, body) if path and line else None
            if not url:
                location = discussion_location(item, show_line=False)
                fallback = f"{FINDING_MARKER}\n{label} {location}{item['body'].strip()}"
                url = update_comment(repo, number, None, fallback)
        if url not in active_urls:
            location = item if line or not match or item.get("related_paths") else match
            links[category].append((location, url))
            active_urls.add(url)

    fixed = set() if incomplete else set(followup.get("fixed", []))
    for old in previous:
        url = discussion_url(old)
        if (
            url in active_urls
            or f"]({old['url']})" in cached_checks
            or (old.get("review_url") and f"]({old['review_url']})" in cached_checks)
        ):
            continue
        link = (old, url)
        category = old["category"]
        if old["ai_resolved"] or old["id"] in fixed:
            links["resolved"].append(link)
            links["fixed_ids"].append(old["id"])
        elif category != "review" and result[f"{category}_audit"]["recommendation"] in (
            "deny",
            "manual",
        ):
            links[category].append(link)
        else:
            links["review"].append(link)
    return links


def render_checks(result=None, links=None, *, default="未完成"):
    def check(name):
        if result is None:
            return default
        decision = result[f"{name}_audit"]["recommendation"]
        if decision == "allow":
            return "✅ PASS"
        label = PENDING_LABEL if decision == "deny" else "🟠 需人工审核"
        return "  \n".join(discussion_rows(label, links[name])) or label

    return (
        f"**Security Check**\n\n{check('security')}\n\n**Copyright Check**\n\n{check('copyright')}"
    )


def retained_discussions(card, cached_checks=""):
    if not card:
        return ""
    displayed = set()
    lines = []
    markers = []
    for line in card["body"].splitlines():
        line = line.rstrip()
        link = re.search(r"\[查看讨论\]\(([^)]+)\)$", line)
        if link and link[1] not in displayed and link[0] not in cached_checks:
            lines.append(line.strip())
            displayed.add(link[1])
        elif line.startswith(("<!-- pr-review-agent:fixed ", "<!-- pr-review-agent:superseded ")):
            markers.append(line)
    details = ""
    if lines:
        details = (
            "\n\n<details>\n<summary>上次审查的讨论</summary>\n\n"
            + "  \n".join(lines)
            + "\n\n</details>"
        )
    return details + "".join(f"\n{marker}" for marker in markers)


def incomplete_review(repo, reason):
    message = INCOMPLETE_REASONS[reason]
    if reason != "conflict":
        message += f"PR 作者或维护者可评论 `{RETRY_COMMAND}` 重试。"
    return (
        f"{INCOMPLETE_MARKER}{reason} -->\n"
        f"### ⚠️ INCOMPLETE · [查看运行]({workflow_url(repo)})\n\n{message}\n\n---\n"
    )


def render_review(links):
    lines = discussion_rows(PENDING_LABEL, links["review"])
    lines.extend(discussion_rows("✅ AI 复核通过", links["resolved"]))
    if not lines:
        lines.append("未完成" if links["incomplete"] else "✅ PASS")
    body = REVIEW_SECTION + "\n\n" + "  \n".join(lines)
    for state in ("fixed", "superseded"):
        ids = links.get(f"{state}_ids")
        if ids:
            marker = " ".join(sorted(ids))
            # A long-running PR can outgrow a single comment with just the IDs.
            if len(marker) > CARD_LIMIT // 2:
                marker = "z:" + base64.b64encode(zlib.compress(marker.encode())).decode()
            body += f"\n<!-- pr-review-agent:{state} {marker} -->"
    return body + links.get("retained", "")


def card_sections(checks, review):
    return f"{checks}\n\n---\n\n{review}" if checks else review


def limit_card(body):
    if len(body) <= CARD_LIMIT:
        return body
    note = "\n\n部分讨论链接已省略，完整讨论见 PR 时间线。"
    rows = body.splitlines(keepends=True)
    excess = len(body) + len(note) - CARD_LIMIT
    # Keep the audit, retry instructions and hidden IDs. Drop resolved links first.
    for prefix in ("✅ AI 复核通过", ""):
        for i in range(len(rows) - 1, -1, -1):
            if rows[i].startswith(prefix) and "[查看讨论](" in rows[i]:
                excess -= len(rows[i])
                rows[i] = ""
                if excess <= 0:
                    return "".join(rows).rstrip() + note
    return "".join(rows)[: CARD_LIMIT - len(note)].rsplit("\n", 1)[0] + note


def publish_audit(
    repo, number, head, base, result=None, *, allowed_by=None, audit_required=True, reason=None
):
    if result is not None:
        audit_required = result["audit_required"]
    comments = bot_comments(repo, number)
    card = review_card(comments)
    marker = f"{AUDIT_MARKER}{head} -->"
    old = card["body"] if card and card["body"].startswith(marker) else ""
    old_header, _, old_audit = old.partition("\n### Security Audit · ")
    details = old_audit.partition("\n\n")[2]
    base_ref = os.environ.get("PR_REVIEW_BASE_REF") or (result or {}).get("pr", {}).get("base_ref")
    live_base, blocker = check_current_pr(repo, number, head, base, base_ref)
    status = None
    approver = allowed_by
    checks = ""
    if not blocker and not allowed_by and not audit_required:
        approval = recorded_approval(repo, number, head, base)
        if not approval:
            raise ValueError("missing prior audit approval for this snapshot")
        approver = approval["approved_by"]
        if approver:
            checks = details.partition(REVIEW_SECTION)[0].rstrip().removesuffix("\n\n---")
        else:
            checks = render_checks(default="✅ PASS")
    finding_error = None
    if not blocker and result is not None:
        try:
            links = publish_findings(repo, number, head, result, comments, checks)
            reason = links["incomplete"]
        except API_ERRORS as exc:
            # Recheck the head and publish the retry state before failing the step.
            finding_error = exc
            result, reason = None, "publish"
    if not blocker:
        live_base, blocker = check_current_pr(repo, number, head, live_base, base_ref)
    if blocker:
        if allowed_by:
            raise ValueError(INCOMPLETE_REASONS[blocker])
        result, reason = None, blocker
    if allowed_by:
        status = "success", f"manually allowed by @{allowed_by}"
        if not details and card:
            details = retained_discussions(card).lstrip()
            if details:
                details = f"{REVIEW_SECTION}\n\n{details}"
    elif result is None:
        reason = reason or "unknown"
        label = "未执行" if reason == "conflict" else "未完成"
        if reason in SNAPSHOT_BLOCKERS or (reason == "setup" and audit_required):
            # An unreviewed snapshot must not count as an audit for /allow.
            status = "error", f"review={reason}"
            checks = render_checks(default=label)
        elif audit_required:
            status = (
                "error",
                PUBLISH_FAILED if reason == "publish" else "security=manual copyright=manual",
            )
            checks = render_checks(default=label)
        details = card_sections(checks, f"{REVIEW_SECTION}\n\n{label}")
        details += retained_discussions(card, checks)
    else:
        if audit_required:
            sec = result["security_audit"]["recommendation"]
            copy = result["copyright_audit"]["recommendation"]
            status = audit_state(sec, copy), f"security={sec} copyright={copy}"
            checks = render_checks(result, links)
        details = card_sections(checks, render_review(links))

    if status and not allowed_by:
        # An automated run may have started before a maintainer issued /allow.
        approval = recorded_approval(repo, number, head, base)
        if approval and approval["approved_by"]:
            approver, status = approval["approved_by"], None
            if not card:
                card = review_card(bot_comments(repo, number))

    title = f"### Security Audit · `{head[:8]}`"
    if approver:
        title += f" · ✅ Allowed by @{approver}"
    # Retries and manual approvals may reuse rows from an older card.
    details = re.sub(
        r"^(?:🟠 待处理|(?:👤|-) 人工确认解决) · ",
        f"{PENDING_LABEL} · ",
        details,
        flags=re.MULTILINE,
    )
    header = old_header if allowed_by and old_header else marker
    if reason:
        header += f"\n{incomplete_review(repo, reason)}"
    body = f"{header}\n{title}\n\n{details}".rstrip()
    try:
        # Only publish an approval after the card for this head is visible.
        url = update_comment(repo, number, card, limit_card(body))
        if status:
            post_audit_status(repo, number, head, live_base, *status)
    except API_ERRORS:
        if status and not allowed_by:
            try:
                post_audit_status(repo, number, head, live_base, "error", PUBLISH_FAILED)
            except API_ERRORS as exc:
                print(f"Could not record the failed publication: {exc}", file=sys.stderr)
        # Fetch again in case GitHub accepted a new comment but the response was lost.
        current = review_card(bot_comments(repo, number))
        if allowed_by and old:
            body = old
        elif not reason:
            pending = card_sections(render_checks(default="未同步"), f"{REVIEW_SECTION}\n\n未完成")
            body = (
                f"{marker}\n{incomplete_review(repo, 'publish')}\n"
                f"### Security Audit · `{head[:8]}`\n\n{pending}{retained_discussions({'body': details})}"
            )
        update_comment(repo, number, current, limit_card(body))
        raise
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as stream:
            stream.write(f"[PR Review]({url})\n")
    if finding_error is not None:
        raise finding_error


def gate_main():
    """Check NPU CI admission or record a permission-checked /allow for the current head."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--expected-head-sha", required=True)
    parser.add_argument("--allow-by")
    args = parser.parse_args()
    repo = os.environ["GITHUB_REPOSITORY"]
    pr = gh_json(f"repos/{repo}/pulls/{args.pr}")
    head, base = pr["head"]["sha"], pr["base"]["sha"]
    if head != args.expected_head_sha:
        raise ValueError("PR head changed before NPU CI admission")
    if args.allow_by:
        comment = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["comment"]
        if not audited_before(repo, args.pr, head, comment["created_at"]):
            raise ValueError(
                f"PR #{args.pr} at {head} had no audit result before this comment. "
                "Post /allow again after the first audit attempt finishes."
            )
        publish_audit(repo, args.pr, head, base, allowed_by=args.allow_by)
        return
    if not recorded_approval(repo, args.pr, head, base):
        raise ValueError(
            "NPU CI requires both checks to pass or a maintainer's /allow for this PR head"
        )
    print(f"Trusted PR Security Audit passed for PR #{args.pr} at {head}")


def publish_main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--result", type=Path)
    source.add_argument("--incomplete", nargs="?", const="unknown", choices=INCOMPLETE_REASONS)
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--expected-head-sha", required=True)
    parser.add_argument("--expected-base-sha", required=True)
    parser.add_argument("--audit-required", choices=("true", "false"), required=True)
    args = parser.parse_args()

    repo = os.environ["GITHUB_REPOSITORY"]
    head, base = args.expected_head_sha, args.expected_base_sha
    required = args.audit_required == "true"
    if args.incomplete:
        publish_audit(repo, args.pr, head, base, audit_required=required, reason=args.incomplete)
        return

    result = json.loads(args.result.read_text(encoding="utf-8"))
    snapshot = result["pr"]
    if snapshot["number"] != args.pr:
        raise ValueError("review result PR number does not match the requested PR")
    if snapshot["head_sha"] != head or snapshot["base_sha"] != base:
        raise ValueError("review result SHA does not match the workflow snapshot")
    base_ref = os.environ.get("PR_REVIEW_BASE_REF")
    if base_ref and snapshot.get("base_ref") != base_ref:
        raise ValueError("review result target branch does not match the workflow snapshot")

    if result.get("schema_version") != 2 or result.get("audit_required") is not required:
        raise ValueError("unexpected audit schema or mode")
    validate_audits(result, required)
    publish_audit(repo, args.pr, head, base, result)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: pr_review.py {prepare|review|publish|gate} [args...]")
    command = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    commands = {
        "prepare": prepare_main,
        "review": review_main,
        "publish": publish_main,
        "gate": gate_main,
    }
    if command not in commands:
        raise SystemExit(f"unknown command: {command}")
    try:
        commands[command]()
    except ReviewIncomplete as exc:
        if command != "review" or not os.environ.get("GITHUB_OUTPUT"):
            raise
        workflow_outputs(incomplete=exc.reason)
        if exc.reason not in SNAPSHOT_BLOCKERS:
            raise
        print(f"Review incomplete: {exc}", file=sys.stderr)
    except ReviewSkipped as exc:
        if command not in {"review", "publish"}:
            raise
        print(f"Skipping {command}: {exc}", file=sys.stderr)
        if command == "review":
            workflow_outputs(skipped="true")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"pr_review failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
