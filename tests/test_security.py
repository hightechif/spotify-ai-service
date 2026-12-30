import unittest
from app.security import (
    mask_credential,
    sanitize_tool_args,
    sanitize_log_message,
    ConnectionRateLimiter,
)


class TestSecurityUtilities(unittest.TestCase):
    def test_mask_credential(self):
        # Empty or None
        self.assertEqual(mask_credential(None), "")
        self.assertEqual(mask_credential(""), "")

        # Short credential <= 10 characters
        self.assertEqual(mask_credential("short123"), "[REDACTED]")

        # Normal token
        token = "BQC1234567890abcdefghijklmnopqrstuvwxyz"
        masked = mask_credential(token)
        self.assertTrue(masked.startswith("BQC123"))
        self.assertTrue(masked.endswith("wxyz"))
        self.assertIn("...***...", masked)
        self.assertNotIn("abcdefgh", masked)

    def test_sanitize_tool_args(self):
        args = {
            "track_name": "Bohemian Rhapsody",
            "access_token": "BQC9876543210zyxwvutsrqponmlkjihgfedcba",
            "volume_percent": 80,
            "secret": "super_secret_string",
        }
        sanitized = sanitize_tool_args(args)

        self.assertEqual(sanitized["track_name"], "Bohemian Rhapsody")
        self.assertEqual(sanitized["volume_percent"], 80)
        self.assertNotEqual(sanitized["access_token"], args["access_token"])
        self.assertIn("...***...", sanitized["access_token"])
        self.assertNotEqual(sanitized["secret"], args["secret"])

    def test_sanitize_log_message(self):
        raw_msg = "Request Authorization: Bearer BQC_token_value_sample_1234567890"
        sanitized = sanitize_log_message(raw_msg)
        self.assertNotIn("BQC_token_value_sample_1234567890", sanitized)
        self.assertIn("Bearer BQC_to...***...7890", sanitized)


if __name__ == "__main__":
    unittest.main()
