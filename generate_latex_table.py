#!/usr/bin/env python3
"""
Script to generate LaTeX tables from aggregated experiment results.
Reads results from ./results directory and creates formatted tables comparing
KAN, ReLUKAN, and MLP models for each architecture type (Transformer, CNN, Basic).
"""

import json
import os
import glob
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np


def parse_experiment_name(
    experiment_dir: str,
) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    """
    Parse experiment directory name to extract dataset, noise level, and model type.

    Args:
        experiment_dir: Directory name like 'noisy_CWRU_noise_0.0_kan_conv_classifier'

    Returns:
        Tuple of (dataset, noise_level, model_type)
    """
    # Pattern: noisy_DATASET_noise_LEVEL_MODEL_TYPE or no_noise_DATASET_noise_LEVEL_MODEL_TYPE
    pattern = r"(?:noisy_([A-Z]+)|no_noise_([A-Za-z]+))_noise_([+-]?\d+\.?\d*)_(.+)"
    match = re.match(pattern, experiment_dir)

    if match:
        # Either group 1 (noisy) or group 2 (no_noise) will be populated
        dataset = match.group(1) if match.group(1) else match.group(2)
        noise_level = float(match.group(3))
        model_type = match.group(4)
        return dataset, noise_level, model_type

    return None, None, None


def get_model_category(model_type: str) -> str:
    """
    Categorize model type into KAN, ReLUKAN, or MLP.

    Args:
        model_type: Model type string like 'kan_conv_classifier'

    Returns:
        Model category: 'KAN', 'ReLUKAN', or 'MLP'
    """
    if model_type.startswith("relu_kan"):
        return "ReLUKAN"
    elif "kan" in model_type:
        return "KAN"
    elif "mlp" in model_type:
        return "MLP"
    else:
        return "Unknown"


def get_architecture_type(model_type: str) -> str:
    """
    Get the architecture type from model type.

    Args:
        model_type: Model type string like 'kan_conv_classifier'

    Returns:
        Architecture type: 'CNN', 'Transformer', or 'Basic'
    """
    if "conv" in model_type:
        return "CNN"
    elif "transformer" in model_type:
        return "Transformer"
    else:
        return "Basic"


def format_metric_with_ci(
    mean: float,
    ci_low: float,
    ci_high: float,
    is_percentage: bool = True,
    decimals: int = 3,
) -> str:
    """
    Format a metric with confidence interval for LaTeX.

    Args:
        mean: Mean value
        ci_low: Lower confidence interval
        ci_high: Higher confidence interval
        is_percentage: Whether to format as percentage
        decimals: Number of decimal places

    Returns:
        Formatted string like '$0.996\\pm0.003$'
    """
    if is_percentage:
        mean_val = mean / 100 if mean > 1 else mean
        std_val = (ci_high - ci_low) / 2 / 100 if mean > 1 else (ci_high - ci_low) / 2
    else:
        mean_val = mean
        std_val = (ci_high - ci_low) / 2

    return f"${mean_val:.{decimals}f}\\pm{std_val:.{decimals}f}$"


def load_results() -> Dict:
    """
    Load all results from the results directory.

    Returns:
        Dictionary with structure: {dataset: {noise_level: {model_category: {arch: metrics}}}}
    """
    results = {}
    results_dir = Path(
        "/home/soroosh/Projects/kan-vs-mlp-bearing-fault/results/results"
    )

    # Find all results.json files
    result_files = glob.glob(str(results_dir / "*/results.json"))

    print(f"Found {len(result_files)} result files")

    for result_file in result_files:
        experiment_dir = Path(result_file).parent.name
        dataset, noise_level, model_type = parse_experiment_name(experiment_dir)
        print(
            f"Found dataset: {dataset}, noise level: {noise_level}, model type: {model_type}"
        )

        if dataset is None or noise_level is None or model_type is None:
            continue

        model_category = get_model_category(model_type)
        arch_type = get_architecture_type(model_type)

        # Load the JSON data
        try:
            with open(result_file, "r") as f:
                data = json.load(f)

            # Extract metrics from the first model (should only be one)
            models = data.get("models", {})
            if not models:
                continue

            model_name = list(models.keys())[0]
            model_data = models[model_name]

            # Get aggregate metrics
            agg_metrics = model_data.get("aggregate_metrics", {})
            if not agg_metrics:
                continue

            # Structure: results[dataset][noise_level][model_category][arch_type] = metrics
            if dataset not in results:
                results[dataset] = {}
            if noise_level not in results[dataset]:
                results[dataset][noise_level] = {}
            if model_category not in results[dataset][noise_level]:
                results[dataset][noise_level][model_category] = {}

            results[dataset][noise_level][model_category][arch_type] = agg_metrics

        except (json.JSONDecodeError, FileNotFoundError) as e:
            print(f"Error loading {result_file}: {e}")
            continue

    return results


def find_best_performance_for_arch(
    results: Dict,
    dataset: str,
    noise_level: float,
    architecture: str,
    metric: str = "validation_accuracy",
) -> Tuple[str, float]:
    """
    Find the best performing model for a given dataset, noise level, and architecture.

    Args:
        results: Results dictionary
        dataset: Dataset name
        noise_level: Noise level
        architecture: Architecture type
        metric: Metric to compare (default: 'validation_accuracy')

    Returns:
        Tuple of (best_model_category, best_value)
    """
    best_value = -1
    best_model = None

    if dataset not in results or noise_level not in results[dataset]:
        return None, -1

    for model_category, archs in results[dataset][noise_level].items():
        if architecture in archs:
            metrics = archs[architecture]
            value = metrics.get(metric, {}).get("mean", -1)
            if value > best_value:
                best_value = value
                best_model = model_category

    return best_model, best_value


def generate_latex_table_for_architecture(
    results: Dict, dataset: str, architecture: str
) -> str:
    """
    Generate LaTeX table for a specific architecture comparing different models.

    Args:
        results: Results dictionary
        dataset: Dataset to generate table for
        architecture: Architecture type ('CNN', 'Transformer', 'Basic')

    Returns:
        LaTeX table string
    """
    if dataset not in results:
        return f"No results found for dataset {dataset}"

    # Get available noise levels and sort them
    noise_levels = sorted(results[dataset].keys())

    # Check if this architecture has any data
    has_data = False
    for noise_level in noise_levels:
        for model_category in ["KAN", "ReLUKAN", "MLP"]:
            if (
                model_category in results[dataset][noise_level]
                and architecture in results[dataset][noise_level][model_category]
            ):
                has_data = True
                break
        if has_data:
            break

    if not has_data:
        return f"No data found for {architecture} architecture in {dataset} dataset"

    # Create header
    header_cols = ["No Noise" if nl == 0.0 else f"{int(nl)} dB" for nl in noise_levels]
    arch_name = "Fully-Connected" if architecture == "Basic" else architecture
    header = "\\begin{table}[htbp]\n"
    header += "    \\centering\n"
    header += f"    \\caption{{Fault Detection Performance of KAN, ReLUKAN, and MLP with {arch_name} Architecture under Different Noise Levels on {dataset} Dataset}}\n"
    header += f"    \\label{{tab:{architecture.lower()}_kan_mlp}}\n"
    header += "    \\begin{tabular}{l|" + "c" * len(header_cols) + "}\n"
    header += "    \\hline\n"
    header += (
        "    \\textbf{Model / Metric}& " + " & ".join(header_cols) + " \\\\ \\hline\n"
    )

    table_content = ""

    # Process each model category
    model_categories = ["KAN", "ReLUKAN", "MLP"]

    for model_category in model_categories:
        # Check if this model category has data for this architecture
        has_model_data = False
        for noise_level in noise_levels:
            if (
                noise_level in results[dataset]
                and model_category in results[dataset][noise_level]
                and architecture in results[dataset][noise_level][model_category]
            ):
                has_model_data = True
                break

        if not has_model_data:
            continue

        # Add model header
        table_content += f"    \\multicolumn{{{len(header_cols)+1}}}{{c}}{{\\textbf{{{model_category}}}}} \\\\ \\hline\n"

        # Add metrics
        metrics_to_show = [
            ("Accuracy", "validation_accuracy", True),
            ("Precision (Macro Average)", "macro_avg.precision", False),
            ("Recall (Macro Average)", "macro_avg.recall", False),
            ("F1 Score (Macro Average)", "macro_avg.f1", False),
        ]

        for metric_name, metric_path, is_percentage in metrics_to_show:
            row = f"    {metric_name}   & "

            row_values = []
            for noise_level in noise_levels:
                # Check if we have data for this noise level, model, and architecture
                if (
                    noise_level in results[dataset]
                    and model_category in results[dataset][noise_level]
                    and architecture in results[dataset][noise_level][model_category]
                ):

                    metrics = results[dataset][noise_level][model_category][
                        architecture
                    ]

                    # Navigate through nested metric path
                    current = metrics
                    for part in metric_path.split("."):
                        current = current.get(part, {})

                    if isinstance(current, dict) and "mean" in current:
                        mean_val = current["mean"]
                        ci_low = current.get("ci_low", mean_val)
                        ci_high = current.get("ci_high", mean_val)

                        formatted_value = format_metric_with_ci(
                            mean_val, ci_low, ci_high, is_percentage
                        )

                        # Check if this is the best performance for this noise level and architecture
                        if metric_name == "Accuracy":
                            best_model, best_value = find_best_performance_for_arch(
                                results,
                                dataset,
                                noise_level,
                                architecture,
                                "validation_accuracy",
                            )

                            # Bold the best performance
                            if best_model == model_category:
                                formatted_value = f"\\boldmath{{{formatted_value}}}"

                        row_values.append(formatted_value)
                    else:
                        row_values.append("--")
                else:
                    row_values.append("--")

            row += " & ".join(row_values) + " \\\\\n"
            table_content += row

        table_content += "    \\hline\n"

    # Close table
    footer = "    \\end{tabular}\n"
    footer += "\\end{table}\n"

    return header + table_content + footer


def main():
    """Main function to generate and save the LaTeX tables for each architecture."""
    print("Loading results from ./results directory...")
    results = load_results()

    if not results:
        print("No results found!")
        return

    print(f"Found results for datasets: {list(results.keys())}")

    # Generate tables for each architecture
    dataset = "cwru"
    if dataset in results:
        architectures = [
            ("Transformer", "transformer.tex"),
            ("Basic", "fully-connected.tex"),
            ("CNN", "cnn.tex"),
        ]

        for arch_name, filename in architectures:
            print(f"Generating LaTeX table for {arch_name} architecture...")
            latex_table = generate_latex_table_for_architecture(
                results, dataset, arch_name
            )

            # Save to file
            output_path = Path(f"data/tex/{filename}")
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, "w") as f:
                f.write(latex_table)

            print(f"LaTeX table saved to {output_path}")
            print(f"\n{arch_name} table preview:")
            print(latex_table)
            print("\n" + "=" * 80 + "\n")
    else:
        print(f"No results found for {dataset} dataset")
        print("Available datasets:", list(results.keys()))


if __name__ == "__main__":
    main()
