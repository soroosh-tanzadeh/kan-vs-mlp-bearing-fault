# KAN vs MLP for Bearing Fault Classification

A comprehensive comparison of Kolmogorov-Arnold Networks (KANs) and Multi-Layer Perceptrons (MLPs) for bearing fault diagnosis using vibration signal analysis.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Datasets](#datasets)
  - [CWRU Bearing Dataset](#cwru-bearing-dataset)
  - [PU Bearing Dataset](#pu-bearing-dataset)
- [Model Architectures](#model-architectures)
- [Usage](#usage)
  - [Training Models](#training-models)
  - [Hyperparameter Tuning](#hyperparameter-tuning)
  - [Model Validation](#model-validation)
  - [Results Upload](#results-upload)
- [Experiment Configuration](#experiment-configuration)
- [Project Structure](#project-structure)
- [Results](#results)
- [Contributing](#contributing)
- [Credits](#credits)
- [License](#license)

---

## Overview

This project provides a comprehensive framework for comparing Kolmogorov-Arnold Networks (KANs) with traditional Multi-Layer Perceptrons (MLPs) in the context of bearing fault classification. The framework supports multiple datasets, various model architectures, and extensive experimental configurations including noise robustness testing.

### Key Research Questions
- How do KANs perform compared to MLPs for bearing fault diagnosis?
- What is the impact of different fusion strategies (early vs late fusion)?
- How robust are these models to noise in vibration signals?
- Which architectures provide the best trade-off between accuracy and computational efficiency?

## Features

- **Multiple Model Architectures**: KAN, MLP, CNN, and Transformer-based classifiers
- **Dual Dataset Support**: CWRU and PU bearing datasets
- **Noise Robustness Testing**: Configurable SNR levels for training and testing
- **Comprehensive Evaluation**: Cross-validation, hyperparameter tuning, and detailed metrics
- **Visualization**: Training curves, confusion matrices, and performance comparisons
- **Reproducible Experiments**: Seed-based reproducibility and experiment tracking

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/soroosh-tanzadeh/kan-vs-mlp-bearing-fault.git
   cd kan-vs-mlp-bearing-fault
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Datasets

### CWRU Bearing Dataset

The Case Western Reserve University (CWRU) Bearing Dataset is the primary dataset used in this project.

#### Dataset Characteristics
- **Source**: Case Western Reserve University Bearing Data Center
- **Sampling Rate**: 12 kHz and 48 kHz
- **Motor Loads**: 0, 1, 2, 3 hp (corresponding to 1730, 1750, 1772, 1797 RPM)
- **Channels**: Drive-end (DE) and Fan-end (FE) accelerometer data
- **Window Size**: 2048 samples per segment

#### Fault Conditions

| Fault Type           | Label | Description                    |
|---------------------|-------|--------------------------------|
| Normal              | 0     | Healthy bearing condition      |
| 0.007-Ball          | 1     | Ball fault, 0.007" diameter   |
| 0.014-Ball          | 2     | Ball fault, 0.014" diameter   |
| 0.021-Ball          | 3     | Ball fault, 0.021" diameter   |
| 0.007-InnerRace     | 4     | Inner race fault, 0.007"      |
| 0.014-InnerRace     | 5     | Inner race fault, 0.014"      |
| 0.021-InnerRace     | 6     | Inner race fault, 0.021"      |
| 0.007-OuterRace     | 7     | Outer race fault, 0.007"      |
| 0.014-OuterRace     | 8     | Outer race fault, 0.014"      |
| 0.021-OuterRace     | 9     | Outer race fault, 0.021"      |

### PU Bearing Dataset

The Paderborn University (PU) Bearing Dataset provides an additional evaluation benchmark with different characteristics.

#### Dataset Characteristics
- **Source**: Paderborn University, Chair of Design and Drive Technology
- **Sampling Rate**: 64 kHz
- **Bearing Type**: 6203 deep groove ball bearing
- **Measurement Setup**: Radial and axial accelerometers
- **Operating Conditions**: Various speed and load combinations
- **Window Size**: 2048 samples per segment

#### Fault Conditions

| Fault Type    | Label | Description                           |
|---------------|-------|---------------------------------------|
| Healthy       | 0     | Normal bearing operation              |
| InnerRace     | 1     | Inner race fault (artificial damage)  |
| OuterRace     | 2     | Outer race fault (artificial damage)  |

#### Key Differences from CWRU
- **Higher Sampling Rate**: 64 kHz vs 12/48 kHz in CWRU
- **Different Bearing Type**: 6203 vs 6205 in CWRU  
- **Fewer Fault Categories**: 3 classes vs 10 classes in CWRU
- **Real Bearing Damage**: Some datasets include real-world bearing damage
- **Extended Operating Conditions**: More diverse speed and load combinations

#### PU Dataset Structure
The PU dataset is organized into different measurement campaigns:
- **K001-K006**: Healthy bearing measurements
- **KA01-KA16**: Outer race fault measurements  
- **KI01-KI08**: Inner race fault measurements

Each measurement includes multiple repetitions under different operating conditions, providing rich data for robust model evaluation.

## Model Architectures

The framework implements various neural network architectures for comparison:

### KAN-Based Models
- **KAN Classifier**: Basic fully-connected KAN
- **ReLU-KAN Classifier**: KAN with ReLU activation functions
- **KAN Conv Classifier**: Convolutional layers with KAN classification head
- **KAN Transformer Encoder**: Transformer encoder with KAN classification

### MLP-Based Models
- **MLP Classifier**: Traditional fully-connected neural network
- **MLP Conv Classifier**: Convolutional layers with MLP classification head
- **MLP Transformer Encoder**: Transformer encoder with MLP classification

### Hybrid Architectures
- **ReLU-KAN Conv**: Convolutional layers with ReLU-KAN classification
- **Transformer variants**: Multiple transformer-based architectures with different classification heads

## Usage

### Training Models

#### Basic Training
```bash
# Train all models with default configuration
python train.py

# Train specific models
python train.py --models kan_classifier mlp_classifier

# Use specific experiment configuration
python train.py --experiment noise_baseline
```

#### Advanced Training Options
```bash
# Train with custom noise levels
python train.py --experiment noise_baseline --noise-levels -6.0 -3.0 0.0 3.0 6.0

# Train with cross-validation
python train.py --experiment baseline --cv-folds 5

# Train with specific number of random splits
python train.py --experiment baseline --splits 10
```

### Hyperparameter Tuning

```bash
# Basic hyperparameter optimization
python tuner.py --model kan_transformer_encoder_classifier --trials 50

# Advanced tuning with custom search space
python tuner.py --model mlp_classifier --trials 100 --timeout 3600
```

### Model Validation

```bash
# Validate a trained model
python validate.py \
  --model_path results/baseline_noise_0.0_kan_classifier/models/best_model.pt \
  --model kan_classifier \
  --experiment validation_test

# Validate with noise testing
python validate.py \
  --model_path results/baseline_noise_0.0_mlp_classifier/models/best_model.pt \
  --model mlp_classifier \
  --experiment noise_validation \
  --noise-level -3.0
```

### Results Upload

```bash
# Upload results to remote server
python upload_results.py

# Upload specific experiment results
python upload_results.py --experiment baseline_noise_0.0_kan_classifier
```

## Experiment Configuration

The framework supports various experimental setups through the `experiment_configs.py` file:

### Available Experiments
- **baseline**: Standard train/test split without noise
- **noise_baseline**: Training and testing with configurable noise levels
- **cross_validation**: K-fold cross-validation experiments
- **robustness_test**: Systematic noise robustness evaluation

### Configuration Parameters
```python
{
    "name": "experiment_name",
    "model_name": "kan_classifier",
    "number_of_random_splits": 1,
    "test_with_noise": True,
    "test_noise_config": {"snr_dB": -3.0},
    "train_augmentation": False,
    "train_noise_config": {"snr_dB": 0.0},
    "rpms": ["1730", "1750", "1772", "1797"],
    "exps": ["12DriveEndFault"],
    "scoring_method": "accuracy"
}
```

## Project Structure

```
kan-vs-mlp-bearing-fault/
├── datasets/                    # Dataset implementations
│   ├── __init__.py
│   ├── cwru_dataset.py         # CWRU dataset loader
│   └── pu_dataset.py           # PU dataset loader
├── models/                      # Model architectures
│   ├── __init__.py
│   ├── kan_classifier.py       # KAN-based models
│   ├── mlp_classifier.py       # MLP-based models
│   ├── kan_conv.py             # Convolutional KAN models
│   ├── cnn.py                  # CNN architectures
│   ├── transformer.py          # Transformer models
│   ├── embedding.py            # Embedding layers
│   ├── positional_encoder.py   # Positional encoding
│   ├── kan_relu.py             # ReLU-KAN implementation
│   └── lean_kan.py             # Lightweight KAN implementation
├── utils/                       # Utility functions
│   ├── callbacks.py            # Training callbacks
│   ├── display.py              # Visualization utilities
│   ├── train.py                # Training utilities
│   ├── validate.py             # Validation utilities
│   └── results.py              # Results handling
├── results/                     # Experiment results
│   ├── [experiment_name]/       # Individual experiment results
│   │   ├── history/             # Training history (CSV)
│   │   ├── images/              # Generated plots
│   │   ├── models/              # Saved model checkpoints
│   │   └── results.json         # Experiment summary
├── data/                        # Dataset storage
├── logs/                        # Training logs
├── train.py                     # Main training script
├── tuner.py                     # Hyperparameter optimization
├── validate.py                  # Model validation script
├── upload_results.py            # Results upload utility
├── model_configs.py             # Model configuration definitions
├── experiment_configs.py        # Experiment configuration generator
├── metadata.txt                 # CWRU dataset metadata
├── pu_metadata.txt             # PU dataset metadata
├── requirements.txt             # Python dependencies
├── speed_comparison.ipynb       # Performance comparison notebook
└── README.md                    # This file
```

## Results

### Performance Summary
The project provides comprehensive performance evaluation across different model architectures and experimental conditions.

#### Key Findings
- **Best Overall Performance**: Transformer-based models achieve highest accuracy
- **KAN vs MLP**: Performance varies by architecture and dataset complexity
- **Noise Robustness**: Models show different robustness characteristics
- **Computational Efficiency**: Trade-offs between accuracy and speed

### Visualization
Results include comprehensive visualizations:
- Training and validation curves
- Confusion matrices for each model
- Performance comparison charts
- Noise robustness analysis
- Model architecture diagrams

### TensorBoard Visualization
View training progress and results using TensorBoard:
```bash
tensorboard --logdir=logs/
```
Then open `http://localhost:6006` in your browser to view real-time training metrics, model graphs, and performance comparisons.

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-model`)
3. Commit your changes (`git commit -am 'Add new model architecture'`)
4. Push to the branch (`git push origin feature/new-model`)
5. Create a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/

# Format code
black .
isort .
```

## Credits

### Datasets
- **CWRU Bearing Dataset**: Case Western Reserve University Bearing Data Center
- **PU Bearing Dataset**: Paderborn University, Chair of Design and Drive Technology

### Implementation References
- [Paderborn Bearing Dataset Processing](https://github.com/JvdHoogen/paderborn_bearing)
- [Few-shot Transformer with Mahalanobis Distance](https://github.com/HungVu307/Few-shot-via-ensembling-Transformer-with-Mahalanobis-distance)
- [Offshore Wind Farm Data](https://www02.smt.ufrj.br/~offshore/mfs/page_01.html#SEC1)
- [Damavand Dataset Processing](https://github.com/amirberenji1995/damavand/blob/main/damavand/datasets/digestors.py)

### Libraries and Frameworks
- **PyTorch**: Deep learning framework
- **PyKAN**: Kolmogorov-Arnold Networks implementation
- **scikit-learn**: Machine learning utilities
- **NumPy**: Numerical computing
- **Matplotlib**: Visualization

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Note**: This project is part of ongoing research in bearing fault diagnosis using advanced neural network architectures. Results and methodologies are continuously being improved and validated.
