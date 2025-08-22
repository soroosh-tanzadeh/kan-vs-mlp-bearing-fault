def create_experiments(
    name: str,
    test_with_noise: bool,
    train_augmentation: bool,
    scoring_method: str,
    noise_levels: list[float] = [0.0],
    models: list[str] = [],
    v2: bool = False,
) -> list[dict]:
    experiments = []
    for noise_level in noise_levels:
        for model_name in models:
            experiment_name = f"{name}_noise_{noise_level}_{model_name}"
            experiments.append(
                {
                    "name": experiment_name,
                    "model_name": model_name,
                    "test_with_noise": test_with_noise,
                    "test_noise_config": {
                        "snr_dB": noise_level,
                    },
                    "train_augmentation": train_augmentation,
                    "train_noise_config": {
                        "snr_dB": noise_level,
                    },
                    "v2": v2,
                    "rpms": ["1730", "1750", "1772", "1797"],
                    "exps": ["12DriveEndFault"],
                    "scoring_method": scoring_method,
                }
            )
    return experiments
