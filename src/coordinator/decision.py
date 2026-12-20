"""Strict final-line decision parser shared across all harnesses.

Step 1 (proving that an invocation completed cleanly and extracting its final
answer) belongs to each harness integration. This module implements Step 2 only:
validating the decision line of an already verified final answer.
"""

from __future__ import annotations

from dataclasses import dataclass

ALLOWED_DECISIONS: dict[str, frozenset[str]] = {
    "CODER": frozenset({"SUBMIT", "ESCALATE"}),
    "REVIEWER": frozenset({"APPROVE", "REQUEST_CHANGES", "ESCALATE"}),
}


class DecisionParseError(ValueError):
    """Raised when a completed agent answer lacks a valid final decision."""


@dataclass(frozen=True)
class ParsedDecision:
    decision: str
    report_text: str
    body_text: str


def parse_decision(role: str, text: str | None) -> ParsedDecision:
    """Parse and strictly validate the final decision line for `role`.

    Rules:
    - Require a non-empty response containing at least one nonblank report line
      before the final nonempty line.
    - Strip surrounding whitespace from the final nonempty line.
    - Unwrap at most one matching pair of double asterisks (`**TOKEN**`).
    - Match the remaining string exactly (case-sensitive) against the tokens
      permitted for `role`. No prose scanning or fallback heuristics.
    """
    role_key = role.upper()
    allowed = ALLOWED_DECISIONS.get(role_key)
    if allowed is None:
        raise DecisionParseError(f"Unknown role for decision parsing: {role!r}")

    if not text or not text.strip():
        raise DecisionParseError("Final response is empty.")

    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        raise DecisionParseError("Final response contains only whitespace.")

    decision_line = lines[-1].strip()
    body_lines = lines[:-1]
    if not any(line.strip() for line in body_lines):
        raise DecisionParseError(
            f"Final response has no report body before decision line {decision_line!r}."
        )

    # Deliberately unwrap at most one exact **...** pair without inner stripping,
    # so malformed wrappers like `** APPROVE **`, `****APPROVE****`, or `**APPROVE`
    # are rejected rather than guessed.
    if (
        len(decision_line) >= 4
        and decision_line.startswith("**")
        and decision_line.endswith("**")
    ):
        token = decision_line[2:-2]
    else:
        token = decision_line

    if token not in allowed:
        all_known = ALLOWED_DECISIONS["CODER"] | ALLOWED_DECISIONS["REVIEWER"]
        if token in all_known:
            raise DecisionParseError(
                f"Decision {token!r} is not permitted for role {role_key}."
            )
        raise DecisionParseError(
            f"Malformed or unrecognized decision line {decision_line!r} for role {role_key}."
        )

    return ParsedDecision(
        decision=token,
        report_text="\n".join(lines),
        body_text="\n".join(body_lines).rstrip(),
    )
