from torch.optim import Adam
from models import (
    ClassifierConv5BlockModel,
    TransformerEncoderClassifierMLP,
    TransformerEncoderClassifierKAN,
    KANClassifier,
    MlpClassifier,
    TransformerEncoderClassifierReLUKAN,
    MLPClassifierEarlyFusionModel,
)
from utils.callbacks import create_early_stop_cb, create_expo_lr_cb


def linear_embedding_rule(value, hyperparameters):
    if value == "linear" or value == "kan":
        return hyperparameters["embedding_hidden_dim"] == 0
    return hyperparameters["embedding_hidden_dim"] == 0

def get_model_config(num_classes) -> dict: 
    return {
        "kan_transformer_encoder_classifier": get_kan_transformer_encoder_classifier_model_config(num_classes),
        "relu_kan_transformer_encoder_classifier": get_relu_kan_transformer_encoder_classifier_model_config(num_classes),
        "mlp_transformer_encoder_classifier": get_mlp_late_fusion_model_config(num_classes),
        "mlp_early_fusion_classifier": get_mlp_early_fusion_model_config(num_classes),
        "kan_late_fusion_classifier": get_kan_late_fusion_model_config(num_classes),
        "conv_5block_classifier": get_conv_5block_model_config(num_classes),
    }


def get_kan_late_fusion_model_config(num_classes) -> dict:
    return {
        "model": KANClassifier,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "hidden_dim": 60,
            "grid_size": 5,
            "spline_order": 3,
            "num_classes": num_classes,
        },
        "epochs": 20,
    }


def get_mlp_late_fusion_model_config(num_classes) -> dict:
    return {
        "model": MlpClassifier,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "hidden_dim": 1024,
            "num_classes": num_classes,
        },
        "epochs": 20,
    }



def get_conv_5block_model_config(num_classes) -> dict:
    return {
        "model": ClassifierConv5BlockModel,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 2,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_kan_transformer_encoder_classifier_model_config(num_classes) -> dict:
    return {
        "model": TransformerEncoderClassifierKAN,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "search_rules": {
            "embedding_dim": lambda value, hyperparameters: hyperparameters[
                "num_heads"
            ]
            % value
            == 0,
            "embedding_model": linear_embedding_rule,
        },
        "hyperparameters_search_space": {
            "input_dim": [2048],
            "patch_size": [16, 32, 64],
            "positional_encoding": [True, False],
            "num_heads": [1, 2, 4, 8],
            "num_encoders": [1, 2, 3, 4, 5, 6, 8],
            "embedding_dim": [8, 16, 32],
            "embedding_hidden_dim": [0, 64, 128],
            "feedforward_dim": [8, 16, 32],
            "encoder_grid_size": [3, 5],
            "encoder_spline_order": [2, 3],
            "classifier_grid_size": [3, 5, 8],
            "classifier_spline_order": [2, 3],
            "embedding_model": ["kan", "mlp", "linear"],
            "num_classes": [10],
        },
        "hyperparameters": {
            "input_dim": 2048,
            "patch_size": 64,
            "positional_encoding": False,
            "with_class_token": False,
            "num_heads": 8,
            "num_encoders": 1,
            "embedding_dim": 64,
            "feedforward_dim": 32,
            "encoder_grid_size": 5,
            "encoder_spline_order": 3,
            "classifier_grid_size": 5,
            "classifier_spline_order": 3,
            "embedding_model": "linear",
        },
        "epochs": 32,
    }


def get_relu_kan_transformer_encoder_classifier_model_config(num_classes) -> dict:
    return {
        "model": TransformerEncoderClassifierReLUKAN,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "search_rules": {
            "embedding_dim": lambda value, hyperparameters: hyperparameters[
                "num_heads"
            ]
            % value
            == 0,
            "embedding_model": linear_embedding_rule,
        },
        "hyperparameters_search_space": {
            "input_dim": [2048],
            "patch_size": [16, 32, 64],
            "positional_encoding": [True, False],
            "num_heads": [1, 2, 4, 8],
            "num_encoders": [1, 2, 3, 4, 5, 6, 8],
            "embedding_dim": [8, 16, 32],
            "embedding_hidden_dim": [0, 64, 128],
            "feedforward_dim": [8, 16, 32],
            "encoder_grid_size": [3, 5],
            "encoder_spline_order": [2, 3],
            "classifier_grid_size": [3, 5, 8],
            "classifier_spline_order": [2, 3],
            "embedding_model": ["kan", "mlp", "linear"],
            "num_classes": [10],
        },
        "hyperparameters": {
            "input_dim": 2048,
            "patch_size": 64,
            "positional_encoding": False,
            "with_class_token": False,
            "num_heads": 8,
            "num_encoders": 1,
            "embedding_dim": 64,
            "feedforward_dim": 32,
            "encoder_grid_size": 10,
            "encoder_spline_order": 3,
            "classifier_grid_size": 10,
            "classifier_spline_order": 3,
            "embedding_model": "linear",
        },
        "epochs": 32,

