import unittest
from app.intent_detector import FastPathDetector, FastPathIntent


class TestFastPathDetector(unittest.TestCase):
    def test_pause_intents(self):
        queries = [
            "pause",
            "stop",
            "PAUSE",
            "pause music",
            "stop the music!",
            "halt playback",
            "pause the song?",
        ]
        for q in queries:
            intent = FastPathDetector.detect(q)
            self.assertIsNotNone(intent, f"Query '{q}' should match pause intent")
            assert intent is not None
            self.assertEqual(intent.tool_name, "pause_playback")
            self.assertEqual(intent.tool_args, {})
            self.assertEqual(intent.action_type, "pause")

    def test_resume_intents(self):
        queries = [
            "resume",
            "play",
            "unpause",
            "continue",
            "play music",
            "resume the track!",
            "PLAY",
        ]
        for q in queries:
            intent = FastPathDetector.detect(q)
            self.assertIsNotNone(intent, f"Query '{q}' should match resume intent")
            assert intent is not None
            self.assertEqual(intent.tool_name, "resume_playback")
            self.assertEqual(intent.tool_args, {})
            self.assertEqual(intent.action_type, "resume")

    def test_skip_next_intents(self):
        queries = ["next", "skip", "next song", "skip track", "skip next!", "NEXT"]
        for q in queries:
            intent = FastPathDetector.detect(q)
            self.assertIsNotNone(intent, f"Query '{q}' should match next intent")
            assert intent is not None
            self.assertEqual(intent.tool_name, "skip_next")
            self.assertEqual(intent.tool_args, {})
            self.assertEqual(intent.action_type, "next")

    def test_skip_previous_intents(self):
        queries = ["prev", "previous", "back", "previous track", "replay", "skip back!"]
        for q in queries:
            intent = FastPathDetector.detect(q)
            self.assertIsNotNone(intent, f"Query '{q}' should match previous intent")
            assert intent is not None
            self.assertEqual(intent.tool_name, "skip_previous")
            self.assertEqual(intent.tool_args, {})
            self.assertEqual(intent.action_type, "previous")

    def test_volume_intents(self):
        test_cases = [
            ("volume 80", 80),
            ("set volume to 50%", 50),
            ("volume 100", 100),
            ("volume: 25", 25),
            ("set volume 0%", 0),
            ("volume 150", 100),
            ("mute", 0),
            ("mute the music", 0),
        ]
        for q, expected_vol in test_cases:
            intent = FastPathDetector.detect(q)
            self.assertIsNotNone(intent, f"Query '{q}' should match volume intent")
            assert intent is not None
            self.assertEqual(intent.tool_name, "set_volume")
            self.assertEqual(intent.tool_args, {"volume_percent": expected_vol})
            self.assertEqual(intent.action_type, "volume")

    def test_llm_fallback_queries(self):
        llm_queries = [
            "play Bohemian Rhapsody",
            "play Queen",
            "play some relaxing piano music",
            "search for Taylor Swift",
            "recommend upbeat songs for running",
            "what song is this?",
            "who sings this track?",
            "tell me a joke about music",
            "how loud is it?",
            "create a workout playlist",
            "",
            "   ",
        ]
        for q in llm_queries:
            intent = FastPathDetector.detect(q)
            self.assertIsNone(intent, f"Query '{q}' should fall back to LLM (got {intent})")


if __name__ == "__main__":
    unittest.main()
