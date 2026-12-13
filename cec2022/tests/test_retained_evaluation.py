import sys
import tempfile
import unittest
from unittest.mock import patch
from tools import evaluate_retained

class RetainedEvaluationTests(unittest.TestCase):
    def test_each_function_uses_its_own_retained_algorithm(self):
        with tempfile.TemporaryDirectory() as output:
            with patch.object(sys, "argv", ["evaluate_retained", "--all-functions", "--output-dir", output]), patch.object(evaluate_retained, "_run_function") as evaluate:
                evaluate_retained.main()
            self.assertEqual(evaluate.call_count, 12)
            for function_id, call in enumerate(evaluate.call_args_list, 1):
                self.assertEqual(call.args[0], function_id)
                expected = (evaluate_retained.ROOT / "generated_algorithms" / f"F{function_id:02d}.py").read_text(encoding="utf-8")
                self.assertEqual(call.args[1], expected)
                self.assertEqual(call.args[2].name, f"F{function_id:02d}")

if __name__ == "__main__":
    unittest.main()
