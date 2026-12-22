"""Local tests; do not contact Qdrant or OpenRouter."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from load_test import invoke, percentile, read_questions, summarize


class LoadTestTests(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile(list(range(1, 21)), 95), 19)
        self.assertIsNone(percentile([], 95))

    def test_success_and_empty_sources(self):
        data = {"answer": "No evidence", "latency_s": 0.1, "sources": []}
        row = invoke([sys.executable, "-c", f"print({json.dumps(json.dumps(data))})"], 10)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["source_count"], 0)

    def test_rate_limit(self):
        cmd = [sys.executable, "-c", "import sys; sys.stderr.write('429'); sys.exit(1)"]
        self.assertEqual(invoke(cmd, 10)["error"], "rate_limit")

    def test_invalid_json(self):
        cmd = [sys.executable, "-c", "print('not JSON')"]
        self.assertEqual(invoke(cmd, 10)["error"], "invalid_or_empty_json")

    def test_timeout(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(2)"]
        self.assertEqual(invoke(cmd, 0.1)["error"], "timeout")

    def test_summary(self):
        rows = [
            {"status": "ok", "wall_s": 5.0, "pipeline_s": 2.0},
            {"status": "error", "wall_s": 10.0, "error": "timeout"},
        ]
        result = summarize(rows, 10.0, "baseline", 2)
        self.assertEqual(result["wall_p95_s"], 5.0)
        self.assertEqual(result["successful_rps"], 0.1)
        self.assertEqual(result["error_rate_pct"], 50.0)
        self.assertFalse(result["wall_slo_observed"])

    def test_all_errors(self):
        result = summarize([{"status": "error", "error": "timeout", "wall_s": 5}], 5, "agentic", 1)
        self.assertIsNone(result["wall_p95_s"])
        self.assertEqual(result["successful_rps"], 0)
        self.assertFalse(result["wall_slo_observed"])

    def test_questions_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.json"
            path.write_text(json.dumps([{"id": n, "question": f"Question {n}"} for n in range(10)]))
            sample, warm = read_questions(path, 4, 42)
            self.assertEqual((sample, warm), read_questions(path, 4, 42))
            self.assertEqual(len(sample), 4)
            self.assertNotIn(warm[0], sample)


if __name__ == "__main__":
    unittest.main()
