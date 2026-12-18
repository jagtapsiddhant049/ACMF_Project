from datetime import datetime, timezone
import unittest

from context_manager import evaluate_context, identify_intent, select_context


class AdaptiveContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 10, 22, tzinfo=timezone.utc)

    def test_weather_pin_scopes_out_other_locations(self) -> None:
        memories = [
            {
                "memory_id": 1,
                "content": "Weather preferences for PIN 412213",
                "frequency": 1,
                "usefulness": 0.5,
                "last_used": self.now,
            },
            {
                "memory_id": 2,
                "content": "Frequent weather checks for PIN 400001",
                "frequency": 50,
                "usefulness": 1.0,
                "last_used": self.now,
            },
            {
                "memory_id": 3,
                "content": "Favorite pasta recipe",
                "frequency": 30,
                "usefulness": 1.0,
                "last_used": self.now,
            },
        ]

        result = select_context("What is the weather for PIN 412213?", memories, 128, self.now)

        self.assertEqual(identify_intent("weather for PIN 412213"), {"intent": "weather", "pin": "412213"})
        self.assertEqual([item["memory_id"] for item in result["selected"]], [1])
        self.assertEqual(result["pin"], "412213")
        excluded = {item["memory_id"]: item["reason"] for item in result["excluded"]}
        self.assertIn("Different location", excluded[2])
        self.assertIn("scoped", excluded[3])

    def test_budget_excludes_low_ranked_memories_and_full_history_costs_more(self) -> None:
        memories = [
            {"content": "My preferred meeting time is 9am", "frequency": 5, "usefulness": 0.8,
             "last_used": self.now},
            {"content": "My preferred meeting place is the main office", "frequency": 1, "usefulness": 0.5,
             "last_used": self.now},
        ]
        result = select_context("What is my preferred meeting time?", memories, 9, self.now)
        history = [
            {"role": "user", "content": "What is my preferred meeting time?"},
            {"role": "assistant", "content": "Earlier unrelated discussion about a pasta recipe."},
            {"role": "user", "content": "My preferred meeting time is 9am"},
        ]

        self.assertLessEqual(result["used_tokens"], 9)
        self.assertTrue(result["excluded"])
        comparison = evaluate_context("What is my preferred meeting time?", result["selected"], history)
        self.assertLess(comparison["adaptive_tokens"], comparison["full_history_tokens"])
        self.assertGreater(comparison["adaptive_relevance"], comparison["full_history_relevance"])

    def test_follow_up_inherits_location_and_selects_recent_turns(self) -> None:
        history = [
            {"role": "user", "content": "What is the weather for PIN 412213?", "created_at": self.now},
            {"role": "assistant", "content": "I cannot verify live weather for PIN 412213.",
             "created_at": self.now},
        ]

        result = select_context("What about Friday?", [], 128, self.now, recent_history=history)

        self.assertEqual(result["intent"], "weather")
        self.assertEqual(result["pin"], "412213")
        self.assertEqual(result["selected"][0]["source"], "conversation")
        self.assertTrue(any("412213" in item["content"] for item in result["selected"]))


if __name__ == "__main__":
    unittest.main()