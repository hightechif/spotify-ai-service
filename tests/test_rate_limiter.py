import asyncio
import time
import unittest
from app.security import ConnectionRateLimiter


class TestConnectionRateLimiter(unittest.TestCase):
    def test_allows_within_limit(self):
        limiter = ConnectionRateLimiter(max_requests=5, window_seconds=10.0)
        for _ in range(5):
            self.assertTrue(limiter.check_and_record())
        self.assertEqual(limiter.current_count, 5)

    def test_rejects_exceeding_limit(self):
        limiter = ConnectionRateLimiter(max_requests=3, window_seconds=10.0)
        self.assertTrue(limiter.check_and_record())
        self.assertTrue(limiter.check_and_record())
        self.assertTrue(limiter.check_and_record())
        # 4th request exceeds max_requests=3
        self.assertFalse(limiter.check_and_record())
        self.assertFalse(limiter.check_and_record())

    def test_window_expiration(self):
        limiter = ConnectionRateLimiter(max_requests=2, window_seconds=0.05)
        self.assertTrue(limiter.check_and_record())
        self.assertTrue(limiter.check_and_record())
        self.assertFalse(limiter.check_and_record())

        # Sleep past window_seconds
        time.sleep(0.06)
        # Should be allowed again
        self.assertTrue(limiter.check_and_record())


if __name__ == "__main__":
    unittest.main()
