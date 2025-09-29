import os
import json
import math
import argparse
import numpy as np
from matplotlib import pyplot as plt
from experiment_configs import create_experiments


nameReplace = {
    "kan_conv_classifier": "CKAN",
    "relu_kan_conv_classifier": "ReLU-CKAN",
    "mlp_conv_classifier": "Conv",
    "relu_kan_conv_classifier_small": "ReLU-CKAN Small",
    "kan_conv_classifier_small": "CKAN Small",
    "mlp_conv_classifier_small": "Conv Small",
}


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
            "precision_mean": precision["mean"] * 100,
            "recall_mean": recall["mean"] * 100,
            "f1_mean": f1["mean"] * 100,
            "accuracy": f"{acc['mean']:.4}±{accRange:.4}",
            "precision": f"{precision['mean']*100:.4}±{precisionRange:.4}",
            "recall": f"{recall['mean']*100:.4}±{recallaccRange:.4}",
            "f1": f"{f1['mean']*100:.4}±{f1Range:.4}",
        }

    with open(f"results/results_{name}.json", "w") as resultsFile:
        json.dump(results, resultsFile)

    plot_radar_chart(results, output_file=f"results/results_radar_chart_{name}.png")


def plot_radar_chart(data, output_file="radar_chart.png"):
    # Metrics to display
    metrics = ["accuracy_mean", "precision_mean", "recall_mean", "f1_mean"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    num_metrics = len(metrics)

    # Prepare data
    models = list(data.keys())
    values = [
        [data[model][metric] / 100 for metric in metrics] for model in models
    ]  # Normalize to 0-1
    # Close the loop for each model
    values = [v + [v[0]] for v in values]

    # Angles for each metric
    angles = [n / float(num_metrics) * 2 * math.pi for n in range(num_metrics)]
    angles += angles[:1]  # Close the loop

    # Initialize the polar plot
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # Define a custom color palette for high distinguishability
    custom_colors = [
        "#e41a1c",  # Red
        "#377eb8",  # Blue
        "#4daf4a",  # Green
        "#984ea3",  # Purple
        "#ff7f00",  # Orange
        "#ffff33",  # Yellow
        "#a65628",  # Brown
        "#f781bf",  # Pink
        "#999999",  # Gray
        "#66c2a5",  # Teal
        "#fc8d62",  # Coral
        "#8da0cb",  # Light Purple
    ]
    # Cycle through colors if there are more models than colors
    colors = [custom_colors[i % len(custom_colors)] for i in range(len(models))]

    # Plot each model
    for idx, (model_values, model) in enumerate(zip(values, models)):
        if model in nameReplace:
            model = nameReplace[model]
        ax.fill(angles, model_values, color=colors[idx], alpha=0.3, label=model)
        ax.plot(angles, model_values, color=colors[idx], linewidth=2.5)

    # Add metric labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=12)

    min_value = 0  # Slightly below the
    max_value = np.array(values).max() + 0.05  # Slightly above the max
    max_value = min(max_value, 1.0)

    # Set radial limits and labels to emphasize 80% to 90% range
    ax.set_rscale("linear")
    ax.set_ylim(min_value, max_value)
    ax.set_yticks(np.arange(min_value, max_value + 0.01, 0.20))
    ax.set_yticklabels(
        [f"{int(y * 100)}%" for y in np.arange(min_value, max_value + 0.01, 0.20)],
        fontsize=10,
    )

    # Add legend
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save the plot
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Radar chart saved as {output_file}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train bearing fault detection models")
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=[
            # "mlp_classifier",
            # "relu_kan_classifier",
            # "kan_classifier",
            # "mlp_transformer_encoder_classifier",
            # "relu_kan_transformer_encoder_classifier",
            # "kan_transformer_encoder_classifier",
            "kan_conv_classifier",
            "relu_kan_conv_classifier",
            "mlp_conv_classifier",
            # "relu_kan_conv_classifier_small",
            # "kan_conv_classifier_small",
            # "mlp_conv_classifier_small",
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
