from torch.optim import Adam
from models import (
    MlpConvClassifierModel,
    TransformerEncoderClassifierMLP,
    TransformerEncoderClassifierKAN,
    KANClassifier,
    ReLUKANClassifier,
    MlpClassifier,
    KANConvClassifierModel,
    TransformerEncoderClassifierReLUKAN,
    ReLUKANConvClassifierModel,
    KANConvClassifierModelSmall,
    ReLUKANConvClassifierModelSmall,
    MlpConvClassifierModelSmall,
)
from utils.callbacks import create_early_stop_cb, create_expo_lr_cb


def linear_embedding_rule(value, hyperparameters):
    if value == "linear" or value == "kan":
        return hyperparameters["embedding_hidden_dim"] == 0
    return hyperparameters["embedding_hidden_dim"] == 0


def get_model_config(num_classes) -> dict:
    return {
        ## Transformer models
        "kan_transformer_encoder_classifier": get_kan_transformer_encoder_classifier_model_config(
            num_classes
        ),
        "relu_kan_transformer_encoder_classifier": get_relu_kan_transformer_encoder_classifier_model_config(
            num_classes
        ),
        "mlp_transformer_encoder_classifier": get_mlp_transformer_encoder_classifier_model_config(
            num_classes
        ),
        ## Full Connected models
        "mlp_classifier": get_mlp_classifier_model_config(num_classes),
        "kan_classifier": get_kan_classifier_model_config(num_classes),
        "relu_kan_classifier": get_relu_kan_classifier_model_config(num_classes),
        ## Convolutional models
        "kan_conv_classifier": get_kan_conv_classifier_model_config(num_classes),
        "kan_conv_classifier_small": get_kan_conv_classifier_small_config(num_classes),
        "mlp_conv_classifier": get_mlp_conv_classifier_model_config(num_classes),
        "mlp_conv_classifier_small": get_mlp_conv_classifier_small_model_config(
            num_classes
        ),
        "relu_kan_conv_classifier": get_relu_kan_conv_classifier_model_config(
            num_classes
        ),
        "relu_kan_conv_classifier_small": get_relu_kan_conv_classifier_small_config(
            num_classes
        ),
    }


def get_mlp_classifier_model_config(num_classes) -> dict:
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
        "epochs": 32,
    }


def get_kan_classifier_model_config(num_classes) -> dict:
    return {
        "model": KANClassifier,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
            create_early_stop_cb(patience=5, min_delta=0.01),
        ],
        "hyperparameters": {
            "input_dim_per_channel": 2048,
            "spline_order": 3,
            "grid_size": 10,
            "grid_range": [-4, 4],
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_relu_kan_classifier_model_config(num_classes) -> dict:
    return {
        "model": ReLUKANClassifier,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
            create_early_stop_cb(patience=5, min_delta=0.01),
        ],
        "hyperparameters": {
            "input_dim_per_channel": 2048,
            "spline_order": 3,
            "grid_size": 10,
            "grid_range": [-4, 4],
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
            "number_of_channels": 1,
            "num_classes": num_classes,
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
            "number_of_channels": 1,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_mlp_transformer_encoder_classifier_model_config(num_classes) -> dict:
    return {
        "model": TransformerEncoderClassifierMLP,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "input_dim": 2048,
            "patch_size": 64,
            "positional_encoding": False,
            "with_class_token": True,
            "num_heads": 8,
            "num_encoders": 4,
            "embedding_dim": 64,
            "feedforward_dim": 32,
            "number_of_channels": 1,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_kan_conv_classifier_model_config(num_classes) -> dict:
    return {
        "model": KANConvClassifierModel,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 1,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_kan_conv_classifier_small_config(num_classes) -> dict:
    return {
        "model": KANConvClassifierModelSmall,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 1,
            "grid_size": 8,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_mlp_conv_classifier_model_config(num_classes) -> dict:
    return {
        "model": MlpConvClassifierModel,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 1,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_mlp_conv_classifier_small_model_config(num_classes) -> dict:
    return {
        "model": MlpConvClassifierModelSmall,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 1,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }


def get_relu_kan_conv_classifier_model_config(num_classes) -> dict:
    return {
        "model": ReLUKANConvClassifierModel,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 1,
            "num_classes": num_classes,
            "k": 3,
            "grid_range": [-4, 4],
            "grid_size": 5,
        },
        "epochs": 32,
    }


def get_relu_kan_conv_classifier_small_config(num_classes) -> dict:
    return {
        "model": ReLUKANConvClassifierModelSmall,
        "optimizer": lambda m: Adam(m.parameters(), lr=1e-3),
        "callbacks": lambda opt: [
            create_expo_lr_cb(opt, gamma=0.9),
        ],
        "hyperparameters": {
            "num_channels": 1,
            "grid_size": 8,
            "num_classes": num_classes,
        },
        "epochs": 32,
    }
