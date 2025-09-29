#!/usr/bin/env python3
"""
Model Parameter Analysis Script
Analyzes all models from model_configs.py for both PU (3 classes) and CWRU (10 classes) datasets.
Shows number of parameters, FLOPs, and model complexity.
"""

import torch
import torch.nn as nn
import sys
import os
from calflops import calculate_flops

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_configs import get_model_config


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_complexity(model, input_shape):
    flops, macs, params = calculate_flops(
        model=model,
        input_shape=input_shape,
        output_as_string=False,
        print_detailed=False,
        output_precision=8,
    )
    return flops, macs, params


def analyze_model(model_name, model_class, hyperparameters, input_shape, num_classes):
    """Analyze a single model configuration."""
    try:
        # Create model instance
        model = model_class(**hyperparameters)
        model.eval()

        # Estimate FLOPs
        flops, macs, params = calculate_complexity(model, input_shape)

        return {
            "model_name": model_name,
            "num_classes": num_classes,
            "parameters": params,
            "flops": flops,
            "macs": macs,
            "status": "Success",
        }
    except Exception as e:
        return {
            "model_name": model_name,
            "num_classes": num_classes,
            "parameters": 0,
            "flops": 0,
            "macs": 0,
            "status": f"Error: {str(e)}",
        }


def format_number(num):
    """Format large numbers with appropriate suffixes."""
    if num >= 1_000_000_000:
        return f"{num/1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num/1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num/1_000:.2f}K"
    else:
        return str(num)


def print_results_table(results, dataset_name):
    """Print results in a formatted table."""
    print(f"\n{'='*100}")
    print(f"MODEL ANALYSIS FOR {dataset_name.upper()} DATASET")
    print(f"{'='*100}")
    print(
        f"{'Model Name':<45} {'Classes':<8} {'Parameters':<15} {'FLOPs':<15} {'MACs':<12} {'Status':<20}"
    )
    print(f"{'-'*100}")

    for result in results:
        params_str = format_number(result["parameters"])
        flops_str = format_number(result["flops"]) if result["flops"] > 0 else "N/A"

        print(
            f"{result['model_name']:<45} {result['num_classes']:<8} {params_str:<15} {flops_str:<15} {result['macs']:<12,} {result['status']:<20}"
        )


def main():
    """Main analysis function."""
    print("Starting Model Parameter Analysis...")
    print("=" * 100)

    # Dataset configurations
    datasets = {
        "PU": {
            "num_classes": 3,
            "input_shape": (1, 1, 2048),  # (batch_size, channels, sequence_length)
            "description": "PU Dataset - 3 classes (Healthy, InnerRace, OuterRace)",
        },
        "CWRU": {
            "num_classes": 10,
            "input_shape": (1, 1, 2048),  # (batch_size, channels, sequence_length)
            "description": "CWRU Dataset - 10 classes (Normal + 9 fault types)",
        },
    }

    all_results = {}

    for dataset_name, dataset_config in datasets.items():
        print(f"\nAnalyzing {dataset_config['description']}...")

        model_configs = get_model_config(dataset_config["num_classes"])

        results = []

        for model_name, config in model_configs.items():
            print(f"  Analyzing {model_name}...")

            model_class = config["model"]
            hyperparameters = config["hyperparameters"].copy()

            result = analyze_model(
                model_name=model_name,
                model_class=model_class,
                hyperparameters=hyperparameters,
                input_shape=dataset_config["input_shape"],
                num_classes=dataset_config["num_classes"],
            )

            results.append(result)

        all_results[dataset_name] = results
        print_results_table(results, dataset_name)

    # Summary comparison
    print(f"\n{'='*100}")
    print("SUMMARY COMPARISON")
    print(f"{'='*100}")

    # Find models that exist in both datasets
    pu_models = {r["model_name"]: r for r in all_results["PU"]}
    cwru_models = {r["model_name"]: r for r in all_results["CWRU"]}

    common_models = set(pu_models.keys()) & set(cwru_models.keys())

    if common_models:
        print(f"\nModels available in both datasets:")
        print(
            f"{'Model Name':<45} {'PU Params':<15} {'CWRU Params':<15} {'PU FLOPs':<15} {'CWRU FLOPs':<15}"
        )
        print(f"{'-'*100}")

        for model_name in sorted(common_models):
            pu_result = pu_models[model_name]
            cwru_result = cwru_models[model_name]

            pu_params = format_number(pu_result["parameters"])
            cwru_params = format_number(cwru_result["parameters"])

            print(
                f"{model_name:<45} {pu_params:<15} {cwru_params:<15} {pu_result['flops']:<15,} {cwru_result['flops']:<15,}"
            )

    # Parameter statistics
    print(f"\n{'='*100}")
    print("PARAMETER STATISTICS")
    print(f"{'='*100}")

    for dataset_name, results in all_results.items():
        successful_results = [r for r in results if r["status"] == "Success"]
        if successful_results:
            param_counts = [r["parameters"] for r in successful_results]
            min_params = min(param_counts)
            max_params = max(param_counts)
            avg_params = sum(param_counts) / len(param_counts)

            print(f"\n{dataset_name} Dataset:")
            print(f"  Min Parameters: {format_number(min_params)}")
            print(f"  Max Parameters: {format_number(max_params)}")
            print(f"  Avg Parameters: {format_number(avg_params)}")
            print(f"  Total Models: {len(successful_results)}")

    # Model type breakdown
    print(f"\n{'='*100}")
    print("MODEL TYPE BREAKDOWN")
    print(f"{'='*100}")

    for dataset_name, results in all_results.items():
        print(f"\n{dataset_name} Dataset Model Types:")
        model_types = {}
        for result in results:
            if result["status"] == "Success":
                # Extract model type from name
                if "transformer" in result["model_name"]:
                    model_type = "Transformer"
                elif "conv" in result["model_name"]:
                    model_type = "Convolutional"
                elif "kan" in result["model_name"]:
                    model_type = "KAN"
                elif "mlp" in result["model_name"]:
                    model_type = "MLP"
                else:
                    model_type = "Other"

                if model_type not in model_types:
                    model_types[model_type] = []
                model_types[model_type].append(result)

        for model_type, type_results in model_types.items():
            param_counts = [r["parameters"] for r in type_results]
            avg_params = sum(param_counts) / len(param_counts)
            print(
                f"  {model_type}: {len(type_results)} models, avg {format_number(avg_params)} parameters"
            )

    print(f"\n{'='*100}")
    print("Analysis Complete!")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
