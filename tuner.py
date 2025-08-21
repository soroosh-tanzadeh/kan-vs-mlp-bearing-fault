import os
import json
import argparse
from torch import nn
import torch
import numpy as np
from torch.utils.data import DataLoader
from datasets import CWRU
from utils.display import save_history, display_history, display_confusion_matrix
from utils.train import train
from model_configs import get_model_config
from utils.callbacks import ModelCheckpoint
import optuna


number_of_classes = 10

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


def defineModel(model_name: str, trials: optuna.Trial) -> nn.Module:
    model_config = get_model_config(number_of_classes)[model_name]

    adjustable_hyperparameters = model_config["hyperparameters_search_space"].keys()
    for hyperparameter in adjustable_hyperparameters:
        model_config["hyperparameters"][hyperparameter] = trials.suggest_categorical(
            hyperparameter, model_config["hyperparameters_search_space"][hyperparameter]
        )

    ## Check for incompatible hyperparameters
    for hyperparameter_key in model_config["search_rules"].keys():
        hyperparameter_value = model_config["hyperparameters"][hyperparameter_key]
        if not (
            model_config["search_rules"][hyperparameter_key](
                hyperparameter_value, model_config["hyperparameters"]
            )
        ):
            return None

    model = model_config["model"](**model_config["hyperparameters"])
    return model


def load_datasets():
    return (
        CWRU(
            rdir="./data/dataset/CWRU/",
            exps=["12DriveEndFault", "12FanEndFault"],
            rpms=["1730", "1750", "1772", "1797"],
            split_ratio=0.2,
            split="train",
            seed=44,
        ),
        CWRU(
            rdir="./data/dataset/CWRU/",
            exps=["12DriveEndFault", "12FanEndFault"],
            rpms=["1730", "1750", "1772", "1797"],
            split_ratio=0.2,
            split="test",
            seed=44,
        ),
    )


def evaluate_model(model, model_name, device):
    if model is None:
        return -1e9
    # Load dataset
    p = count_parameters(model)

    train_set, test_set = load_datasets()
    train_set.add_noise_to_train_data(snr_dB=6.0, noise_amplitude=0.6)

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)
    print(f"Train set size: {len(train_set)}, Test set size: {len(test_set)}")
    print(
        f"Train Labels: {np.unique(train_set.y_train)}, Test Labels: {np.unique(test_set.y_test)}"
    )

    cfg = get_model_config(number_of_classes)[model_name]
    optimizer = cfg["optimizer"](model)
    callbacks = []
    # Create scheduler callbacks based on config
    if "callbacks" in cfg:
        callbacks = cfg["callbacks"](optimizer)

    history = train(
        model=model,
        epochs=5,
        dataloader_train=train_loader,
        dataloader_val=test_loader,
        optimizer=optimizer,
        callbacks=callbacks,
        criterion=torch.nn.CrossEntropyLoss(),
        device=device,
    )

    acc = history["val_acc"][-1]
    if acc < 0.8:
        return -1e9

    w1, w2 = 1.0, 0.05
    score = w1 * acc - w2 * (p / 1e6)
    return score


def create_objective(model_name, device):
    return lambda trial: evaluate_model(
        defineModel(model_name, trial), model_name, device
    )


def main(models_to_train, n_trials):
    # Device setup
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare directories
    ensure_dir("data/models")
    ensure_dir("results/images")
    ensure_dir("results/history")

    study = optuna.create_study(direction="maximize")
    objective = create_objective(models_to_train[0], device)

    study.optimize(objective, n_trials)

    print("Number of finished trials: ", len(study.trials))
    print("Best trial:")
    trials = study.best_trials

    study_results = []
    for trial in trials:
        study_results.append(
            {"trial_value": trial.value, "hyperparameters": trial.params}
        )

    results_file = "results/results_tuning.json"
    with open(results_file, "w") as f:
        json.dump(study_results, f, indent=4)

    print("Tuning complete, resutls saved on resutls/results_tuning.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train bearing fault detection models")
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=[
            "kan_transformer_encoder_classifier",
            "mlp_transformer_encoder_classifier",
        ],
        help="List of models to train",
    )
    parser.add_argument(
        "-t",
        "--trials",
        type=int,
        default=100,
        help="Number of trials to run",
    )
    args = parser.parse_args()
    main(args.models)
