"""Execution regressions for failures observed in the first BBOB generation."""
import unittest
from bbob_csm_agent.benchmark import evaluate,summarize,ScreeningError


class CandidateExecutionTests(unittest.TestCase):
    def run_code(self,source,fid=1,instance=1,budget=100):
        return evaluate(source,fid,10,instance,4201,budget,30)

    def test_scalar_coordinate_bounds_and_exact_failure_line(self):
        prefix="import numpy as np\ndef optimize(problem, seed):\n    rng=np.random.default_rng(seed)\n    lo,hi=problem.lower,problem.upper\n    x=rng.uniform(lo,hi)\n    problem.evaluate(x)\n"
        bad=prefix+"    x[0]=np.clip(x[0],lo,hi)\n    return x\n"
        row=self.run_code(bad)
        self.assertEqual(row["status"],"failed")
        self.assertEqual(row["candidate_traceback"][-1]["line"],7)
        self.assertEqual(row["feterm"],1);self.assertEqual(row["remaining"],99)
        good=prefix+"    while problem.remaining:\n        x[0]=np.clip(x[0],lo[0],hi[0])\n        problem.evaluate(x+rng.normal(size=problem.dimension)*0.01)\n    return problem.best_x\n"
        self.assertIn(self.run_code(good)["status"],("ok","target_reached"))

    def test_array_scale_requires_elementwise_operations(self):
        prefix="import numpy as np\ndef optimize(problem, seed):\n    rng=np.random.default_rng(seed)\n    sigma=0.2*(problem.upper-problem.lower)\n"
        row=self.run_code(prefix+"    sigma=min(sigma*1.5,5.)\n    return problem.best_x\n",fid=21)
        self.assertEqual(row["status"],"failed");self.assertEqual(row["candidate_traceback"][-1]["line"],5)
        good=prefix+"    while problem.remaining:\n        sigma=np.minimum(sigma*1.5,5.)\n        problem.evaluate(rng.uniform(problem.lower,problem.upper)+rng.normal(size=problem.dimension)*sigma)\n    return problem.best_x\n"
        self.assertIn(self.run_code(good,fid=21)["status"],("ok","target_reached"))

    def test_raw_negative_objective_is_not_target_error(self):
        source="import numpy as np\ndef optimize(problem, seed):\n    rng=np.random.default_rng(seed)\n    problem.evaluate(rng.uniform(problem.lower,problem.upper))\n    if problem.best_y < 1e-12:return problem.best_x\n    while problem.remaining:problem.evaluate(rng.uniform(problem.lower,problem.upper))\n    return problem.best_x\n"
        row=self.run_code(source,instance=3)
        self.assertEqual(row["status"],"failed");self.assertEqual(row["feterm"],1)
        self.assertIn("before target or FE budget",row["error"])
        source=source.replace("    if problem.best_y < 1e-12:return problem.best_x\n","")
        self.assertIn(self.run_code(source,instance=3)["status"],("ok","target_reached"))

    def test_conditional_stage_must_not_leave_budget_unused(self):
        source="import numpy as np\ndef optimize(problem, seed):\n    rng=np.random.default_rng(seed)\n    for _ in range(80):problem.evaluate(rng.uniform(problem.lower,problem.upper))\n    return problem.best_x\n"
        row=self.run_code(source,fid=15)
        self.assertEqual(row["status"],"failed");self.assertEqual(row["remaining"],20)
        with self.assertRaises(ScreeningError) as caught:summarize([row])
        self.assertEqual(caught.exception.failures[0]["feterm"],80)
        self.assertEqual(caught.exception.failures[0]["max_fes"],100)

    def test_candidate_local_private_helper_executes(self):
        source="import numpy as np\nclass Solver:\n    def __init__(self,problem):self.problem=problem\n    def _step(self):self.problem.evaluate(np.zeros(self.problem.dimension))\n    def run(self):\n        while self.problem.remaining:self._step()\n        return self.problem.best_x\ndef optimize(problem, seed):return Solver(problem).run()\n"
        row=self.run_code(source,fid=12)
        self.assertIn(row["status"],("ok","target_reached"))

    def test_benchmark_setup_fault_is_a_system_error(self):
        from unittest.mock import patch
        from bbob_csm_agent.benchmark import worker
        from queue import Queue
        import cocoex
        q=Queue()
        with patch.object(cocoex,"BareProblem",side_effect=RuntimeError("official dependency unavailable")):
            worker("def optimize(problem, seed):return problem.best_x",1,10,1,4201,100,q)
        row=q.get_nowait()
        self.assertEqual(row["status"],"system_error")
        self.assertIn("dependency unavailable",row["error"])

    def test_overflow_is_reported_at_the_update_not_hidden_as_score(self):
        source="import numpy as np\ndef optimize(problem, seed):\n    problem.evaluate(np.zeros(problem.dimension))\n    scale=np.exp(1000.)\n    while problem.remaining:problem.evaluate(np.ones(problem.dimension)*scale)\n    return problem.best_x\n"
        row=self.run_code(source,fid=12)
        self.assertEqual(row["status"],"failed");self.assertEqual(row["feterm"],1)
        self.assertIn("FloatingPointError",row["error"])
        self.assertEqual(row["candidate_traceback"][-1]["line"],4)


if __name__=="__main__":unittest.main()
