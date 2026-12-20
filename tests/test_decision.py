"""Unit tests for the shared strict final-line decision parser."""

from __future__ import annotations

import unittest

from coordinator.decision import DecisionParseError, parse_decision


class DecisionParserTests(unittest.TestCase):
    def test_all_valid_role_and_token_combinations_plain_and_bold(self) -> None:
        cases = [
            ("CODER", "SUBMIT"),
            ("CODER", "ESCALATE"),
            ("REVIEWER", "APPROVE"),
            ("REVIEWER", "REQUEST_CHANGES"),
            ("REVIEWER", "ESCALATE"),
        ]
        for role, token in cases:
            for variant in (token, f"**{token}**", f"  \t{token}  ", f"  **{token}**\t"):
                with self.subTest(role=role, variant=variant):
                    raw = f"Checked behaviour and ran tests.\r\n\r\n{variant}\r\n\n  \n"
                    parsed = parse_decision(role, raw)
                    self.assertEqual(parsed.decision, token)
                    self.assertIn("Checked behaviour", parsed.body_text)

    def test_earlier_quoted_approve_does_not_override_final_line(self) -> None:
        raw = (
            "The test helper printed APPROVE to stdout.\n"
            "Earlier prose also quoted APPROVE.\n"
            "Still broken for names with commas.\n\n"
            "REQUEST_CHANGES\n"
        )
        parsed = parse_decision("REVIEWER", raw)
        self.assertEqual(parsed.decision, "REQUEST_CHANGES")

    def test_rejects_wrong_role_tokens(self) -> None:
        for role, bad in [
            ("CODER", "APPROVE"),
            ("CODER", "REQUEST_CHANGES"),
            ("REVIEWER", "SUBMIT"),
        ]:
            with self.subTest(role=role, bad=bad):
                with self.assertRaises(DecisionParseError):
                    parse_decision(role, f"Report body\n\n{bad}\n")

    def test_rejects_bare_token_without_report_body(self) -> None:
        for raw in ["APPROVE", "\n  \nAPPROVE\n", "**APPROVE**", "   \n**SUBMIT**\n  "]:
            with self.subTest(raw=raw):
                role = "CODER" if "SUBMIT" in raw else "REVIEWER"
                with self.assertRaises(DecisionParseError):
                    parse_decision(role, raw)

    def test_rejects_malformed_case_wrappers_and_prose_tails(self) -> None:
        bad_lines = [
            "approve",
            "Approve",
            "I APPROVE",
            "APPROVE with reservations",
            "**APPROVE",
            "APPROVE**",
            "****APPROVE****",
            "** APPROVE **",
            "`APPROVE`",
            "APPROVE.",
            "Decision: APPROVE",
            "APPROVE\nAdditional trailing prose",
        ]
        for tail in bad_lines:
            with self.subTest(tail=tail):
                with self.assertRaises(DecisionParseError):
                    parse_decision("REVIEWER", f"Report body here.\n\n{tail}\n")

    def test_rejects_empty_or_none(self) -> None:
        for raw in [None, "", "   \r\n\t\n"]:
            with self.subTest(raw=raw):
                with self.assertRaises(DecisionParseError):
                    parse_decision("REVIEWER", raw)


if __name__ == "__main__":
    unittest.main()
