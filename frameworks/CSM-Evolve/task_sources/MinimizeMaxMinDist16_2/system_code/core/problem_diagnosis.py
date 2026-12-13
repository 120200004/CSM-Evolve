# problem_diagnosis.py - Point-distribution optimization
import logging
from typing import Dict

from utils.point_utils import ResponseParser

logger = logging.getLogger(__name__)


class ProblemDiagnosis:
    """Problem diagnosis for point-distribution optimization (n=16, d=2; minimize (d_max/d_min)^2)."""

    def __init__(self, num_points=None):
        self.problem_definition = "Point-distribution problem: place 16 points in the unit square [0,1]^2 and minimize the ratio of the maximum to minimum distance, i.e., (d_max/d_min)^2."
        self.optimization_goals = ["Minimize (d_max/d_min)^2", "Improve the uniformity of the point set"]
        self.constraints = ["All point coordinates must lie in [0,1]"]
        self.search_space_info = "The search space contains the 2-D coordinates of 16 points, for a total of 32 continuous variables."
        self.current_challenges = ["Local optima", "Symmetry traps", "Sensitivity to the initial layout"]
        self.improvement_directions = ["Strengthen global search", "Improve distance-computation efficiency", "Use multistage optimization"]
        self.algorithm_requirements = ["Handle interpoint distances efficiently", "Avoid local optima", "Maintain valid coordinates"]
        self.num_points = num_points
        self.problem_complexity = "High"
        self.special_requirements = []
        self.performance_characteristics = {
            "convergence_speed": "Moderate",
            "min_max_ratio": "To be improved",
            "stability": "Moderate"
        }

    def to_dict(self) -> Dict:
        return {
            "problem_definition": self.problem_definition,
            "optimization_goals": self.optimization_goals,
            "constraints": self.constraints,
            "search_space_info": self.search_space_info,
            "current_challenges": self.current_challenges,
            "improvement_directions": self.improvement_directions,
            "algorithm_requirements": self.algorithm_requirements,
            "problem_size": f"Place {self.num_points} points in the unit square",
            "problem_complexity": self.problem_complexity,
            "special_requirements": self.special_requirements,
            "performance_characteristics": self.performance_characteristics
        }

    def update_from_llm(self, llm_response: str):
        try:
            json_data = ResponseParser.extract_json_from_response(llm_response)
            if json_data:
                self._update_diagnosis(json_data)
                logger.info("Problem diagnosis updated successfully.")
            else:
                logger.warning("Could not parse valid diagnosis data from the LLM response.")
        except Exception as e:
            logger.warning(f"Failed to update problem diagnosis: {e}")

    def _update_diagnosis(self, new_diagnosis: Dict):
        for key, value in new_diagnosis.items():
            if hasattr(self, key):
                setattr(self, key, value)
