# train.py
import os
import json
import argparse
import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from datasets import CWRU, PU_DatasetProcessor, PU_Dataset
from utils.display import (
    display_confusion_matrix_by_pred,
)
from utils.validate import validate_model
from model_configs import get_model_config
from sklearn.metrics import accuracy_score

# Define constants and labels
LABELS = [
    "Normal",
    "0.007-Ball",
    "0.014-Ball",
    "0.021-Ball",
    "0.007-InnerRace",
    "0.014-InnerRace",
    "0.021-InnerRace",
    "0.007-OuterRace",
    "0.014-OuterRace",
    "0.021-OuterRace",
]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def validate(
    experiment_name: str,
    model_path: str,
    model: nn.Module,
    test_loader: DataLoader,
    name,
    device,
    hyperparameters,
):
    images_path = f"results/{experiment_name}/images/"

    y_pred, y_true, validation_loss, _ = validate_model(
        model, test_loader, model_path, device, LABELS
    )

    acc = accuracy_score(y_true, y_pred)

    display_confusion_matrix_by_pred(
        y_pred,
        y_true,
        labels=LABELS,
        save=True,
        normalize=True,
        model_name=name,
        decimas=6,
        store_path=images_path,
    )

    print(f"Validation loss: {validation_loss}, Validation accuracy: {acc * 100}%")

    return {
        "name": name,
        "validation_accuracy": acc * 100,
        "validation_loss": validation_loss,
        "num_params": count_parameters(model),
        "model_path": f"/{experiment_name}/models/{name}.pt",
        "acc_plot": f"/{experiment_name}/images/{name}_acc.png",
        "loss_plot": f"/{experiment_name}/images/{name}_loss.png",
        "confusion_matrix": f"/{experiment_name}/images/{name}_confusion_matrix.png",
        "hyperparameters": hyperparameters,
    }


def main(model_name: str, model_path: str, experiment_name: str, dataset: str):
    global LABELS

    # Device setup
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare directories
    ensure_dir(f"results/{experiment_name}/history")
    ensure_dir(f"results/{experiment_name}/images")
    ensure_dir(f"results/{experiment_name}/models")

    # Load dataset
    if dataset == "PU":
        LABELS = ["Healthy", "InnerRace", "OuterRace"]
        num_classes = 3
        data_processor = PU_DatasetProcessor(
            rdir="./data/dataset/PU", seed=44, force_reload=False
        )
        test_set = PU_Dataset(data_processor.data_test)
        test_loader = DataLoader(test_set, batch_size=32, shuffle=False)
    else:
        LABELS = [
            "Normal",
            "0.007-Ball",
            "0.014-Ball",
            "0.021-Ball",
            "0.007-InnerRace",
            "0.014-InnerRace",
            "0.021-InnerRace",
            "0.007-OuterRace",
            "0.014-OuterRace",
            "0.021-OuterRace",
        ]
        num_classes = 10
        test_set = CWRU(
            rdir="./data/dataset/CWRU/",
            exps=["12DriveEndFault", "12FanEndFault"],
            rpms=["1730", "1750", "1772", "1797"],
            split_ratio=0.2,
            split="test",
            seed=44,
        )
        test_loader = DataLoader(test_set, batch_size=32, shuffle=True)

    # Get model configurations
    model_configs = get_model_config(num_classes)

    results = []

    cfg = model_configs[model_name]
    model = cfg["model"](**cfg["hyperparameters"]).to(device)

    print(
        f"Validating model {model_name}, number of parameters: {count_parameters(model):,}"
    )
    result = validate(
        experiment_name=experiment_name,
        model=model,
        model_path=model_path,
        test_loader=test_loader,
        name=model_name,
        device=device,
        hyperparameters=cfg.get("hyperparameters", {}),  # Pass hyperparameters
    )
    results.append(result)
    save_results(results, experiment_name)


def save_results(new_results, experiment_name):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train bearing fault detection models")
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="model to validate (e.g. mlp_transformer_encoder_classifier_dim64)",
    )
    parser.add_argument(
        "-p",
        "--model_path",
        required=True,
        help="Path to the model to validate",
    )
    parser.add_argument(
        "-e",
        "--experiment",
        default="simple",
        help="Experiment name",
    )
    parser.add_argument(
        "--dataset",
        choices=["CWRU", "PU"],
        default="CWRU",
        help="Dataset to use",
    )

    args = parser.parse_args()
    model = args.model
    experiment_name = args.experiment

    main(model, args.model_path, experiment_name, args.dataset)
