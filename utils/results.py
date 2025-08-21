import os
import json
from .train import ensure_dir


def save_results(new_results, experiment_name, cross_validation=False):
    if cross_validation:
        ensure_dir(f"results/{experiment_name}")
        results_file = f"results/{experiment_name}/results-cross-validation.json"

        all_results = {}

        if os.path.exists(results_file):
            with open(results_file, "r") as f:
                all_results = json.load(f)

        for model_name in new_results:
            if model_name not in all_results:
                all_results[model_name] = new_results[model_name]

        with open(results_file, "w") as f:
            json.dump(all_results, f, indent=4)
        return

    results_file = f"results/{experiment_name}/results.json"
    all_results = {"models": {}}

    if os.path.exists(results_file):
        with open(results_file, "r") as f:
            all_results = json.load(f)

    for res in new_results:
        model_name = res["name"]
        existing = all_results["models"].get(model_name, {})
        # Update if current result has higher validation accuracy
        if res["validation_accuracy"] != existing.get("validation_accuracy", 0):
            all_results["models"][model_name] = res
        # Or lower loss if accuracy is equal
        elif res["validation_accuracy"] == existing.get(
            "validation_accuracy", 0
        ) and res["validation_loss"] != existing.get("validation_loss", float("inf")):
            all_results["models"][model_name] = res

    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=4)
