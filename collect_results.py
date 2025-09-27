import os
import json
import argparse
from experiment_configs import create_experiments


def main(name, experiments: dict):
    results = {}
    for experiment in experiments:
        experiment_name = experiment["name"]
        resultFilePath = f"results/{experiment_name}/results.json"
        if not os.path.exists(resultFilePath):
            print(f"No results found for {experiment_name}")
            continue

        with open(resultFilePath) as resultFile:
            result = json.load(resultFile)
        model_name = experiment["model_name"]
        result = result["models"]
        metrics = result[model_name]["aggregate_metrics"]
        ## validation_accuracy, macro_avg->[precision, recall, f1]

        acc = metrics["validation_accuracy"]
        precision = metrics["macro_avg"]["precision"]
        recall = metrics["macro_avg"]["recall"]
        f1 = metrics["macro_avg"]["f1"]

        accRange = ((acc["ci_high"] - acc["ci_low"]) / 2) / 100
        precisionRange = (precision["ci_high"] - precision["ci_low"]) / 2
        recallaccRange = (recall["ci_high"] - recall["ci_low"]) / 2
        f1Range = (f1["ci_high"] - f1["ci_low"]) / 2

        results[model_name] = {
            "accuracy_mean": acc["mean"],
            "precision_mean": precision["mean"],
            "recall_mean": recall["mean"],
            "f1_mean": f1["mean"],
            "accuracy": f"{acc["mean"] / 100:.4}±{accRange:.4}",
            "precision": f"{precision["mean"] / 100:.4}±{precisionRange:.4}",
            "recall": f"{recall["mean"] / 100:.4}±{recallaccRange:.4}",
            "f1": f"{f1["mean"] / 100:.4}±{f1Range:.4}",
        }

    with open(f"results/results_{name}.json", "w") as resultsFile:
        json.dump(results, resultsFile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train bearing fault detection models")
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=[
            "mlp_classifier",
            "relu_kan_classifier",
            "kan_classifier",
            "mlp_transformer_encoder_classifier",
            "relu_kan_transformer_encoder_classifier",
            "kan_transformer_encoder_classifier",
            "kan_conv_classifier_small",
            "relu_kan_conv_classifier_small",
            "kan_conv_classifier",
            "relu_kan_conv_classifier",
            "mlp_conv_classifier",
        ],
        help="List of models to train",
    )
    parser.add_argument(
        "--noise_level",
        type=float,
        default=0.0,
        required=True,
        help="List of noise levels in snr_dB",
    )
    parser.add_argument(
        "-e",
        "--experiment",
        required=True,
        help="Experiment name",
    )
    parser.add_argument(
        "--dataset",
        choices=["CWRU", "PU"],
        default="CWRU",
        help="Dataset to use",
    )

    parser.add_argument(
        "-n",
        "--name",
        required=True,
        help="Experiment name",
    )

    args = parser.parse_args()
    experiments = create_experiments(
        name=args.experiment,
        test_with_noise=False,
        train_augmentation=False,
        scoring_method="train_validation",
        noise_levels=[args.noise_level],
        models=args.models,
        number_of_random_splits=1,
    )
    # Attach dataset selection to each experiment
    for exp in experiments:
        exp["dataset"] = args.dataset
    main(args.name, experiments)
