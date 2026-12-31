import math
from pathlib import Path
import unittest

from train_toy import run_experiment


class ToyTrainingTests(unittest.TestCase):
    def test_run_returns_measured_checkpoints_and_next_character_probabilities(self):
        story = "Mira found a brass key. The key opened a wooden box. Mira wrote a note. " * 8

        result = run_experiment(story, steps=2, seed=11)
        repeated = run_experiment(story, steps=2, seed=11)

        self.assertEqual([checkpoint["step"] for checkpoint in result["checkpoints"]], [0, 1, 2])
        self.assertEqual(result, repeated)
        for checkpoint in result["checkpoints"]:
            self.assertTrue(math.isfinite(checkpoint["validation_loss"]))
            probabilities = checkpoint["next_characters"]
            self.assertEqual(len(probabilities), 5)
            self.assertTrue(all(0 <= item["probability"] <= 1 for item in probabilities))
            self.assertLessEqual(sum(item["probability"] for item in probabilities), 1.000001)

    def test_demo_story_run_reduces_held_out_loss(self):
        story = (Path(__file__).resolve().parents[1] / "demo" / "story.txt").read_text(encoding="utf-8")

        result = run_experiment(story, steps=50, seed=1337)

        self.assertEqual(result["parameter_count"], 27_520)
        self.assertEqual(result["training_characters"] + result["validation_characters"], len(story))
        self.assertLess(
            result["checkpoints"][-1]["validation_loss"],
            result["checkpoints"][0]["validation_loss"],
        )


if __name__ == "__main__":
    unittest.main()
