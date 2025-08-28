# Vibration Signals Fusion with Kolmogorov Arnold Networks

## Table of Contents

- [Description](#description)
- [Installation](#installation)
- [Project and Experiment Setup](#project-and-experiment-setup)
  - [Dataset Description](#dataset-description)
    - [Fault Conditions](#fault-conditions)
    - [Key Data Characteristics](#key-data-characteristics)
    - [Data Preprocessing](#data-preprocessing)
- [Model Architectures and Results](#model-architectures-and-results)
- [Usage](#usage)
- [Project Structure](#project-structure)

---

## Description

This project explores fusion of vibration signals using Kolmogorov–Arnold Networks (KANs) for bearing fault diagnosis and remaining useful life prediction. The project implements various fusion strategies including early fusion, late fusion, and attention-based fusion mechanisms using KANs and MLPs neural networks.

## Installation

1. Clone the repo:
   ```bash
   git clone git@github.com:soroosh-tanzadeh/kts-fusion.git
   cd kts-fusion
   ```
2. Create/activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

## Project and Experiment Setup

### Dataset Description

We use the CWRU Bearing Dataset with 10 fault conditions covering drive-end signals under loads 0–3 hp.

#### Fault Conditions

| Fault Type      | Label |
| --------------- | ----- |
| Normal          | 0     |
| 0.007-Ball      | 1     |
| 0.014-Ball      | 2     |
| 0.021-Ball      | 3     |
| 0.007-InnerRace | 4     |
| 0.014-InnerRace | 5     |
| 0.021-InnerRace | 6     |
| 0.007-OuterRace | 7     |
| 0.014-OuterRace | 8     |
| 0.021-OuterRace | 9     |

#### Key Data Characteristics

- **Sampling Rate:** 12 kHz
- **Motor Loads:** 0–3 hp (1730, 1750, 1772, 1797 RPM)
- **Window Length:** 2048 samples per segment
- **Channels:** Drive-end (DE) and Fan-end (FE) vibration signals

### Data Preprocessing

The dataset is automatically downloaded and preprocessed:

- Segment each time series into 2048-sample windows
- Apply train/test split with configurable ratio
- Optional noise augmentation for robustness testing
- Support for cross-validation experiments

## Usage

### Training Models

```bash
# Train all models with default experiment configuration
python train.py

# Train specific models
python train.py --models=kan_early_fusion,kan_late_fusion

# Use different experiment configuration
python train.py --experiment=simple_noise_on_training
```

### Hyperparameter Tuning

```bash
# Run hyperparameter optimization
python tuner.py --model kan_transformer_encoder_classifier --trials=50
```

### Validation

```bash
# Validate trained models
python validate.py --model_path=results/simple/models/mlp_transformer_encoder_classifier_dim64.pt --model=mlp_transformer_encoder_classifier_dim64 --experiment=simple_noise_on_test
```

### Upload Results

```bash
# Upload results to web server
python upload_results.py
```

## Project Structure

```
kts-fusion/
├── datasets/                 # Dataset handling
│   ├── cwru_dataset.py      # CWRU bearing dataset implementation
│   └── __init__.py
├── efficient_kan/           # KAN implementation
│   ├── kan.py              # Core KAN modules
│   └── __init__.py
├── models/                  # Model architectures
│   ├── kan_classifier.py   # KAN-based classifiers
│   ├── kan_cnn.py          # KAN-CNN architectures
│   ├── self_attention_fusion.py  # Attention-based fusion
│   ├── transformer.py      # Transformer architectures
│   └── embedding.py        # Embedding layers
├── utils/                   # Utility functions
│   ├── callbacks.py        # Training callbacks
│   ├── display.py          # Visualization utilities
│   └── train.py           # Training utilities
├── results/                # Experiment results
│   ├── simple/            # Simple experiment results
|     ├── history/           # Training histories in csv format
│     ├── images/            # Generated plots
│     └── models/            # Saved models
├── train.py               # Main training script
├── tuner.py               # Hyperparameter tuning
├── validate.py            # Model validation
├── model_configs.py       # Model configurations
├── experiment_configs.py  # Experiment configurations
└── requirements.txt       # Dependencies
```

## Model Architectures and Results

The project implements various fusion strategies for bearing fault diagnosis:

### Available Models

1. **KAN Early Fusion** - Concatenates signals before KAN processing
2. **KAN Late Fusion** - Processes signals separately then fuses
3. **KAN CNN Models** - Convolutional KAN architectures (1, 4, 5 blocks)
4. **Self-Attention Fusion** - Attention-based fusion mechanisms
5. **Transformer Encoder** - Transformer-based classifiers

### Performance Results

Check over [here](https://research-bearing-fault.s3.ir-thr-at1.arvanstorage.ir/index.html)

### Key Findings

- **Best Performance**: Transformer Encoder Classifier (99.85% validation accuracy)
- **Most Efficient**: Transformer Encoder Classifier

- **Fusion Strategy**: Late fusion generally outperforms early fusion for KAN-based models

### Experiment Configurations

The project supports multiple experiment configurations:

- **Simple**: Basic train/test split
- **Cross Validation**: K-fold cross-validation
- **Noise Augmentation**: Training with noise injection
- **Noise Testing**: Testing with noise corruption
- **Combined**: Both training and testing with noise

### Visualization

Results include comprehensive visualizations:

- Training/validation accuracy and loss curves
- Confusion matrices
- Model architecture diagrams
- Performance comparisons

For detailed results and visualizations, check the `results/` directory or run the web server:

```bash
cd results
python webserver.py
```

Then visit `http://localhost:8000` to view the results dashboard.

## Credits:

### Data Split And Preprocessing

- https://github.com/JvdHoogen/paderborn_bearing
- https://github.com/HungVu307/Few-shot-via-ensembling-Transformer-with-Mahalanobis-distance
- https://www02.smt.ufrj.br/~offshore/mfs/page_01.html#SEC1
- https://github.com/amirberenji1995/damavand/blob/main/damavand/datasets/digestors.py