import hydra
import logging 
import os
from pathlib import Path
import subprocess
from utils.utils import init_client, print_hyperlink


ROOT_DIR = str(Path(__file__).resolve().parent)
logging.basicConfig(level=logging.INFO)

@hydra.main(version_base=None, config_path="cfg", config_name="config")
def main(cfg):
    workspace_dir = Path.cwd()
    # Set logging level
    logging.info(f"Workspace: {print_hyperlink(workspace_dir)}")
    logging.info(f"Project Root: {print_hyperlink(ROOT_DIR)}")
    logging.info("Using Algorithm: ReEvo")

    client = init_client(cfg)
    # optional clients for operators (ReEvo)
    long_ref_llm = hydra.utils.instantiate(cfg.llm_long_ref) if cfg.get("llm_long_ref") else None
    short_ref_llm = hydra.utils.instantiate(cfg.llm_short_ref) if cfg.get("llm_short_ref") else None
    crossover_llm = hydra.utils.instantiate(cfg.llm_crossover) if cfg.get("llm_crossover") else None
    mutation_llm = hydra.utils.instantiate(cfg.llm_mutation) if cfg.get("llm_mutation") else None
    
    from reevo import ReEvo

    lhh = ReEvo(cfg, ROOT_DIR, client, long_reflector_llm=long_ref_llm,
                short_reflector_llm=short_ref_llm, crossover_llm=crossover_llm,
                mutation_llm=mutation_llm)

    best_code_overall, best_code_path_overall = lhh.evolve()
    logging.info(f"Best Code Overall: {best_code_overall}")
    best_path = best_code_path_overall.replace(".py", ".txt").replace("code", "response")
    logging.info(f"Best Code Path Overall: {print_hyperlink(best_path, best_code_path_overall)}")
    
    # Run validation and redirect stdout to a file "best_code_overall_stdout.txt"
    best_candidate_path = workspace_dir / "best_candidate.py"
    with open(best_candidate_path, 'w', encoding="utf-8") as file:
        file.writelines(best_code_overall + '\n')
    if os.environ.get("COMPARISON_SEARCH_ONLY") == "1":
        return
    test_script = f"{ROOT_DIR}/problems/{cfg.problem.problem_name}/eval.py"
    test_script_stdout = "best_code_overall_val_stdout.txt"
    logging.info(f"Running validation script...: {print_hyperlink(test_script)}")
    with open(test_script_stdout, 'w', encoding="utf-8") as stdout:
        completed = subprocess.run([os.sys.executable, test_script, "-1", ROOT_DIR, "val"],
                                   stdout=stdout, stderr=subprocess.STDOUT,
                                   env={**os.environ, "REEVO_CANDIDATE_PATH": str(best_candidate_path)})
    if completed.returncode:
        raise RuntimeError(f"Final evaluation failed; inspect {test_script_stdout}")
    logging.info(f"Validation script finished. Results are saved in {print_hyperlink(test_script_stdout)}.")
    
    # Print the results
    with open(test_script_stdout, 'r', encoding="utf-8") as file:
        for line in file.readlines():
            logging.info(line.strip())

if __name__ == "__main__":
    main()
