"""Standing role instructions and prompt assembly for Coder and Reviewer.

The coordinator passes specification, chronological discussion, diffs, and
boundaries faithfully without summarizing prose or scoring findings.
"""

from __future__ import annotations

from .state import TaskPaths, TaskState, short_sha

CODER_STANDING_INSTRUCTIONS = """\
Implement the agreed behaviour in the supplied task workspace. Read the specification and applicable clarifications. Respect the project's conventions. Prefer the smallest design that meets the guarantees. If eliminating an earlier choice would simplify the solution, distinguish changes you can make locally from changes to the agreed design that need the supervisor.

Run appropriate checks. Explain the important changes, the evidence you obtained, any unresolved limitations and any response to prior findings. Prepare the files for the coordinator to commit. Do not manage the submission history or edit coordinator records.

You may dispute a finding. Give concrete evidence, explain the consequence of the requested change and propose an alternative if useful. If your answer needs no code change, submit the explanation against the current version. Escalate a consequential ambiguity, a required design change or a persistent disagreement. Say what decision is needed. Finish with exactly `SUBMIT` when ready for review or `ESCALATE` when you need the supervisor. Put that word alone on the last line after your written report."""

REVIEWER_STANDING_INSTRUCTIONS = """\
Independently evaluate the entire submitted implementation against the agreed specification and the supervisor's clarifications. Use the latest diff to orient yourself. Check relevant earlier code, consequences for existing behaviour and prior findings even where the latest diff is silent. Treat earlier reports as claims to examine.

Run appropriate checks in the supplied environment. Identify the version examined, the evidence, what you could not verify and the practical consequence of material defects. Prefer eliminating the cause of a problem over adding compensating machinery. Distinguish broken guarantees from optional improvements. A different reasonable implementation of a suggestion is acceptable.

Approve a satisfactory implementation. Request changes when a concrete issue warrants correction. Preserve useful nonblocking suggestions without keeping the loop alive for them. Escalate consequential ambiguity, a persistent disagreement or an inability to complete a necessary evaluation. Do not modify the source. Finish the written report with exactly `APPROVE`, `REQUEST_CHANGES` or `ESCALATE` alone on the last line."""


def build_coder_initial_prompt(
    paths: TaskPaths,
    state: TaskState,
    *,
    specification: str,
    discussion: str,
) -> str:
    sections = [
        "# Role: Coder",
        "",
        "## Standing Instructions",
        CODER_STANDING_INSTRUCTIONS,
        "",
        "## Environment and Write Boundaries",
        f"- Task workspace (editable project files): `{paths.workspace_dir}`",
        f"- Scratch directory (writable working directory & temp files): `{paths.scratch_dir}`",
        f"- Read-only records directory: `{paths.records_dir}` (`specification.md`, `discussion.md`)",
        f"- Pinned base commit: `{state.base_commit}`",
        "- Do not write outside the task workspace and scratch directory.",
        "- Do not edit the original user project, coordinator records, or Git history.",
        "- The task workspace intentionally has no `.git` directory (the coordinator manages Git history externally); do not run `git init`.",
        "- Prepare clean project files in the task workspace; the coordinator captures and commits submissions.",
        "",
        "## Agreed Specification",
        specification.rstrip(),
    ]
    if discussion.strip():
        sections.extend(["", "## Public Discussion So Far", discussion.rstrip()])
    sections.extend(
        [
            "",
            "## Response Format",
            "Write a clear report of your changes, checks, and evidence, then finish with either `SUBMIT` or `ESCALATE` alone on the last line.",
        ]
    )
    return "\n".join(sections) + "\n"


def build_coder_resume_prompt(
    paths: TaskPaths,
    state: TaskState,
    *,
    new_discussion: str,
    restored_to_commit: str | None = None,
) -> str:
    sections = [
        "# Coder Continuation",
        "",
        f"- Task workspace: `{paths.workspace_dir}`",
        f"- Scratch directory: `{paths.scratch_dir}`",
        f"- Complete public discussion: `{paths.discussion_file}`",
        f"- Current saved submission: `{state.current_submission or 'none (pinned base ' + state.base_commit + ')'}`",
    ]
    if restored_to_commit:
        sections.extend(
            [
                "",
                "## Workspace Restoration Notice",
                f"Your previous interrupted draft was discarded after authorized continuation. "
                f"The task workspace `{paths.workspace_dir}` has been cleanly restored to commit `{restored_to_commit}` "
                f"(`{short_sha(restored_to_commit)}`). Reconcile your memory with the files currently on disk before editing.",
            ]
        )
    if new_discussion.strip():
        sections.extend(["", "## New Discussion Since Your Last Turn", new_discussion.rstrip()])
    sections.extend(
        [
            "",
            "## Response Format",
            "Address the feedback or clarification in the task workspace (or explain with concrete evidence if no edit is needed). "
            "Finish your written report with `SUBMIT` or `ESCALATE` alone on the last line.",
        ]
    )
    return "\n".join(sections) + "\n"


def build_reviewer_prompt(
    paths: TaskPaths,
    state: TaskState,
    *,
    round_number: int,
    specification: str,
    discussion: str,
    submission_commit: str,
    comparison_commit: str,
    diff_text: str,
) -> str:
    diff_section = (
        diff_text.rstrip()
        if diff_text.strip()
        else "(Empty incremental diff — the coder submitted an explanation without changing code since the previous snapshot.)"
    )
    sections = [
        f"# Role: Independent Reviewer (Round {round_number} of {state.review_limit})",
        "",
        "## Standing Instructions",
        REVIEWER_STANDING_INSTRUCTIONS,
        "",
        "## Pinned Review Target and Boundaries",
        f"- Read-only submitted checkout (Git repository): `{paths.review_dir}`",
        f"- Exact submitted commit under review: `{submission_commit}`",
        f"- Comparison commit for latest diff: `{comparison_commit}`",
        f"- Pinned task base commit: `{state.base_commit}`",
        f"- Scratch directory (writable working directory & temp/test output): `{paths.scratch_dir}`",
        f"- Latest incremental diff file (read-only): `{paths.diff_file}`",
        f"- Records directory (read-only): `{paths.records_dir}`",
        f"- Inspect Git history with `git -C \"{paths.review_dir}\" log` / `git -C \"{paths.review_dir}\" diff {state.base_commit} {submission_commit}`.",
        "- Do not modify the submitted checkout, records, or original project. Direct any test output to scratch.",
        "",
        "## Agreed Specification",
        specification.rstrip(),
        "",
        "## Complete Public Discussion (Chronological)",
        discussion.rstrip() if discussion.strip() else "(No prior discussion recorded.)",
        "",
        f"## Latest Incremental Diff ({short_sha(comparison_commit)} -> {short_sha(submission_commit)})",
        "```diff",
        diff_section,
        "```",
        "",
        "## Response Format",
        "Write your independent evaluation with concrete evidence, then finish with exactly `APPROVE`, `REQUEST_CHANGES`, or `ESCALATE` alone on the last line.",
    ]
    return "\n".join(sections) + "\n"
