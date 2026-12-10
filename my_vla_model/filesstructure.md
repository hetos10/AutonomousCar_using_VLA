# Module 1 — My VLA Model
## Complete Directory Structure and File Responsibilities

**Project:** Prototype Multimodal Vision-Language-Action Model for Autonomous Driving  
**Repository:** `AutonomousCar_using_VLA`  
**Module directory:** `my_vla_model/`  
**Target dataset:** NVIDIA PhysicalAI-Autonomous-Vehicles  
**Benchmark model:** NVIDIA Alpamayo 2 Edge

---

# 1. Complete directory structure

```text
my_vla_model/
│
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── Dockerfile
│
├── configs/
│   ├── dataset_config.yaml
│   ├── camera_config.yaml
│   ├── lidar_config.yaml
│   ├── vehicle_state_config.yaml
│   ├── model_config.yaml
│   ├── fusion_config.yaml
│   ├── cvae_config.yaml
│   ├── training_config.yaml
│   └── evaluation_config.yaml
│
├── data/
│   ├── README.md
│   ├── manifests/
│   │   └── dataset_manifest.json
│   ├── splits/
│   │   ├── train.json
│   │   ├── validation.json
│   │   └── test.json
│   └── processed/
│       └── README.md
│
├── scripts/
│   ├── download_dataset.py
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── generate_splits.py
│   ├── train.py
│   ├── evaluate.py
│   ├── benchmark.py
│   └── run_inference.py
│
├── vla/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── sample_loader.py
│   │   ├── camera_preprocessor.py
│   │   ├── lidar_preprocessor.py
│   │   ├── language_preprocessor.py
│   │   ├── vehicle_state_preprocessor.py
│   │   ├── action_preprocessor.py
│   │   ├── augmentation.py
│   │   └── collate.py
│   │
│   ├── encoders/
│   │   ├── __init__.py
│   │   ├── vision_encoder.py
│   │   ├── language_encoder.py
│   │   ├── lidar_encoder.py
│   │   ├── bev_encoder.py
│   │   └── vehicle_state_encoder.py
│   │
│   ├── fusion/
│   │   ├── __init__.py
│   │   ├── feature_projection.py
│   │   ├── cross_attention.py
│   │   └── multimodal_fusion.py
│   │
│   ├── temporal/
│   │   ├── __init__.py
│   │   ├── temporal_transformer.py
│   │   ├── positional_encoding.py
│   │   └── action_sequence_model.py
│   │
│   ├── cvae/
│   │   ├── __init__.py
│   │   ├── encoder.py
│   │   ├── prior.py
│   │   ├── decoder.py
│   │   ├── latent_sampler.py
│   │   └── cvae_model.py
│   │
│   ├── heads/
│   │   ├── __init__.py
│   │   └── action_head.py
│   │
│   ├── losses/
│   │   ├── __init__.py
│   │   ├── action_loss.py
│   │   ├── kl_loss.py
│   │   └── total_loss.py
│   │
│   └── model/
│       ├── __init__.py
│       ├── vla_model.py
│       └── model_factory.py
│
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   ├── optimizer.py
│   ├── scheduler.py
│   ├── checkpoint.py
│   ├── logger.py
│   └── early_stopping.py
│
├── evaluation/
│   ├── __init__.py
│   ├── action_metrics.py
│   ├── trajectory_metrics.py
│   ├── control_metrics.py
│   ├── latency_metrics.py
│   ├── evaluation_runner.py
│   └── visualization.py
│
├── benchmark/
│   ├── README.md
│   ├── alpamayo/
│   │   ├── alpamayo_loader.py
│   │   ├── alpamayo_preprocessor.py
│   │   ├── alpamayo_inference.py
│   │   └── alpamayo_adapter.py
│   │
│   ├── common/
│   │   ├── sample_matching.py
│   │   ├── coordinate_conversion.py
│   │   ├── ackermann_dynamics.py
│   │   └── benchmark_protocol.py
│   │
│   ├── run_benchmark.py
│   └── generate_report.py
│
├── inference/
│   ├── predictor.py
│   ├── observation_adapter.py
│   ├── action_decoder.py
│   └── inference_config.py
│
├── checkpoints/
│   └── README.md
│
├── results/
│   ├── README.md
│   ├── training/
│   ├── evaluation/
│   ├── benchmark/
│   └── visualizations/
│
└── tests/
    ├── test_dataset.py
    ├── test_preprocessing.py
    ├── test_vision_encoder.py
    ├── test_language_encoder.py
    ├── test_lidar_encoder.py
    ├── test_fusion.py
    ├── test_temporal_transformer.py
    ├── test_cvae.py
    ├── test_action_output.py
    └── test_full_model.py
```

---

# 2. Root-level files

### `README.md`

The main documentation for Module 1.

It must contain:
- Project overview and objectives.
- Selected architecture and model components.
- Complete architecture flow diagram.
- Dataset information and access requirements.
- Installation instructions.
- Training instructions.
- Inference instructions.
- Evaluation and benchmarking procedure.
- Hardware requirements and known limitations.
- Links to research papers and pretrained checkpoints.

### `requirements.txt`

Contains the Python dependencies required by the project.

Expected libraries include:
- `torch`
- `torchvision`
- `transformers`
- `datasets`
- `huggingface_hub`
- `numpy`
- `pandas`
- `pyarrow`
- `opencv-python`
- `Pillow`
- `open3d`
- `PyYAML`
- `scikit-learn`
- `matplotlib`
- `tqdm`
- `tensorboard`
- `pytest`

Exact versions will be pinned after testing the target GPU environment.

### `pyproject.toml`

Defines the Python project configuration.

It will contain:
- Package name and version.
- Python version requirements.
- Build-system configuration.
- Package discovery settings.
- Development and testing configuration.

### `.gitignore`

Prevents large or sensitive files from entering GitHub.

Must exclude:
- Downloaded datasets.
- Processed sensor data.
- Model checkpoints and pretrained weights.
- Training logs.
- Temporary files.
- Python cache files.
- Local environment files.
- Hugging Face authentication tokens.

### `Dockerfile`

Defines a reproducible environment for training and inference.

It will specify:
- CUDA-compatible PyTorch base environment.
- Python dependencies.
- Project installation.
- Working directory.
- Training and inference entry points.

The image must be tested against the actual GPU and CUDA environment before being used for expensive training runs.

---

# 3. Configuration files — `configs/`

These files keep model parameters and experiment settings outside the Python implementation.

### `dataset_config.yaml`

Contains:
- Hugging Face dataset ID.
- Dataset revision.
- Selected dataset split.
- Dataset sample limits.
- Training and validation split settings.
- Camera and LiDAR availability requirements.
- Data loading parameters.
- Dataset filtering conditions.

Dataset ID:

`nvidia/PhysicalAI-Autonomous-Vehicles`

### `camera_config.yaml`

Contains:
- Camera names and selection.
- Image resolution.
- Image normalization values.
- Number of frames per observation.
- Image preprocessing parameters.
- DINOv2 checkpoint name.
- Camera calibration settings.

### `lidar_config.yaml`

Contains:
- Point cloud coordinate frame.
- Point cloud range.
- Point cloud filtering limits.
- Pillar dimensions.
- Maximum points per pillar.
- Maximum number of pillars.
- PointPillars feature dimensions.
- LiDAR preprocessing settings.

### `vehicle_state_config.yaml`

Defines the vehicle-state inputs.

Potential inputs:
- Current longitudinal velocity.
- Current steering angle.
- Yaw rate.
- Vehicle acceleration.
- Previous control command.

It also defines normalization and units.

### `model_config.yaml`

The main architecture configuration.

Contains:
- Vision encoder: DINOv2 ViT-B/14.
- Language encoder: GPT-2 Medium.
- LiDAR encoder: PointPillars.
- BEV feature dimensions.
- Vehicle-state encoder dimensions.
- Feature projection dimensions.
- Temporal Transformer dimensions.
- Pretrained checkpoint paths.
- Freeze/unfreeze settings.
- Model initialization parameters.

### `fusion_config.yaml`

Defines:
- Feature projection dimensions.
- Cross-attention dimensions.
- Number of attention heads.
- Fusion strategy.
- Modality embedding settings.
- Feature alignment parameters.

### `cvae_config.yaml`

Defines:
- Latent dimension.
- Recognition network dimensions.
- Conditional prior dimensions.
- Decoder dimensions.
- KL divergence weight.
- Sampling configuration.
- Number of generated action candidates.

### `training_config.yaml`

Contains:
- Batch size.
- Number of epochs.
- Learning rate.
- Optimizer.
- Weight decay.
- Learning-rate scheduler.
- Gradient accumulation.
- Mixed precision settings.
- Checkpoint frequency.
- Validation frequency.
- Random seed.

### `evaluation_config.yaml`

Contains:
- Evaluation dataset split.
- Evaluation sample count.
- Action normalization settings.
- Evaluation metrics.
- Number of generated candidates.
- Inference batch size.
- Latency measurement settings.

---

# 4. Dataset directory — `data/`

This directory manages dataset information and processed data.

**Important:** The actual NVIDIA dataset and large processed files should remain outside GitHub. The repository should contain only documentation, manifests and lightweight metadata.

### `data/README.md`

Explains:
- How to obtain the dataset.
- How to accept the NVIDIA dataset license.
- How to authenticate with Hugging Face.
- Where downloaded files should be stored.
- Expected dataset structure.
- How preprocessing works.

### `data/manifests/dataset_manifest.json`

Records:
- Dataset ID.
- Dataset revision.
- Download date.
- Selected split.
- Sample identifiers.
- Sensor availability.
- Preprocessing version.

This helps reproduce experiments.

### `data/splits/train.json`

Contains the sample identifiers selected for training.

### `data/splits/validation.json`

Contains the sample identifiers selected for validation.

### `data/splits/test.json`

Contains the held-out test sample identifiers.

The split-generation process must avoid leakage between related clips or episodes.

### `data/processed/README.md`

Documents the expected processed-data format.

The actual processed samples will be stored locally or in external storage.

---

# 5. Dataset preparation scripts — `scripts/`

These are executable entry points for common operations.

### `download_dataset.py`

Responsible for:
- Authenticating with Hugging Face.
- Accessing the NVIDIA PhysicalAI dataset.
- Downloading selected dataset files.
- Saving data to the configured storage location.
- Checking download completeness.

### `inspect_dataset.py`

Used to understand the dataset before training.

It should:
- Inspect dataset columns and metadata.
- Identify camera streams.
- Inspect LiDAR data.
- Inspect vehicle-state information.
- Inspect timestamps and calibration.
- Display sample observations.
- Report missing modalities.

### `prepare_dataset.py`

Runs the complete preprocessing pipeline.

It should:
- Load selected dataset samples.
- Synchronize sensor timestamps.
- Extract camera frames.
- Extract LiDAR point clouds.
- Extract language/navigation instructions.
- Extract vehicle-state information.
- Extract ground-truth actions.
- Save processed samples in the agreed format.

### `generate_splits.py`

Generates reproducible training, validation and testing splits.

It should:
- Read the dataset manifest.
- Filter invalid samples.
- Avoid episode leakage.
- Save sample identifiers.
- Record the random seed and split configuration.

### `train.py`

Main training entry point.

It will:
- Load configuration files.
- Initialize the dataset.
- Initialize the VLA model.
- Initialize the optimizer and scheduler.
- Start the training process.
- Perform validation.
- Save checkpoints.
- Record training metrics.

### `evaluate.py`

Loads a trained checkpoint and evaluates it on the selected evaluation split.

### `benchmark.py`

Runs the comparison between our VLA model and Alpamayo 2 Edge using the common benchmark protocol.

### `run_inference.py`

Loads a trained model and performs inference on an individual observation or batch of observations.

---

# 6. Data processing implementation — `vla/data/`

This package converts raw NVIDIA dataset samples into model-ready inputs.

### `dataset.py`

Implements the PyTorch Dataset class.

It should:
- Read sample identifiers.
- Load the corresponding processed observations.
- Retrieve all required modalities.
- Return observations and target action sequences.
- Handle missing or invalid samples.

Expected output structure:

- Camera observations.
- LiDAR point cloud.
- Navigation instruction.
- Vehicle state.
- Ground-truth action sequence.

### `sample_loader.py`

Handles loading individual samples from the original dataset.

It separates raw dataset access from model-specific preprocessing.

### `camera_preprocessor.py`

Responsible for:
- Loading camera images.
- Selecting the required cameras.
- Resizing images.
- Normalizing pixel values.
- Organizing temporal image frames.
- Preparing tensors for DINOv2.

### `lidar_preprocessor.py`

Responsible for:
- Loading LiDAR point clouds.
- Coordinate transformation.
- Removing invalid points.
- Filtering the point cloud.
- Organizing points for PointPillars.

### `language_preprocessor.py`

Responsible for:
- Extracting navigation instructions.
- Cleaning text.
- Tokenizing text using GPT-2 Medium's tokenizer.
- Generating attention masks.
- Preparing language tokens.

### `vehicle_state_preprocessor.py`

Responsible for:
- Extracting vehicle-state values.
- Handling missing values.
- Normalizing numerical values.
- Preparing vehicle-state tensors.

### `action_preprocessor.py`

Converts ground-truth future vehicle motion into the selected action representation.

Our action output is:

- 64 future steering-angle values.
- 64 future longitudinal-velocity values.

Final target shape:

`[B, 64, 2]`

The implementation must define:
- Steering-angle units.
- Steering sign convention.
- Whether steering represents front-wheel angle or normalized actuator command.
- Velocity units.
- Temporal spacing between consecutive predictions.
- Valid control limits.

### `augmentation.py`

Contains training-time data augmentation.

Possible operations:
- Image brightness and contrast variation.
- Small image perturbations.
- Point-cloud subsampling.
- Point-cloud noise.
- Controlled modality dropout.

Augmentation must preserve the consistency between sensor inputs and corresponding action labels.

### `collate.py`

Combines individual samples into batches.

It should handle:
- Variable-sized point clouds.
- Image tensors.
- Tokenized language inputs.
- Vehicle-state tensors.
- Action targets.
- Padding and attention masks.

---

# 7. Modality encoders — `vla/encoders/`

This package implements the individual input branches of the VLA.

### `vision_encoder.py`

Implements DINOv2 ViT-B/14.

Checkpoint:

`facebook/dinov2-base`

Responsibilities:
- Load the pretrained DINOv2 model.
- Process camera images.
- Extract visual patch embeddings.
- Return image features.
- Support frozen and fine-tuned configurations.

Initial implementation should keep the pretrained encoder frozen to reduce GPU memory requirements.

### `language_encoder.py`

Implements GPT-2 Medium as the language encoder.

Checkpoint:

`openai-community/gpt2-medium`

Responsibilities:
- Load GPT-2 Medium.
- Load its tokenizer.
- Process navigation instructions.
- Extract contextual token representations.
- Return language features and attention masks.

The model will initially be frozen.

GPT-2 is used to encode language context. It is not responsible for directly generating the final steering and velocity commands.

### `lidar_encoder.py`

Implements the PointPillars feature extraction pipeline.

Responsibilities:
- Convert point clouds into vertical pillars.
- Encode pillar point features.
- Scatter pillar features into a 2D pseudo-image.
- Extract spatial features using a 2D backbone.
- Return LiDAR feature maps.

The original PointPillars architecture is designed for 3D object detection. Here, we will use its feature extraction pipeline for multimodal driving perception.

An auxiliary object-detection head can be added later if the selected labels support it.

### `bev_encoder.py`

Handles BEV feature preparation and spatial alignment.

BEV means Bird's-Eye View.

It is a spatial representation rather than an independent pretrained encoder.

Responsibilities:
- Organize LiDAR features in BEV coordinates.
- Handle spatial resolution and coordinate conventions.
- Support camera-to-BEV feature alignment when calibration permits.
- Produce spatially organized features for multimodal fusion.

### `vehicle_state_encoder.py`

Implements a small MLP-based encoder.

It converts numerical vehicle-state inputs into a learned feature representation.

Input examples:
- Current speed.
- Current steering angle.
- Yaw rate.
- Acceleration.

Output: vehicle-state feature embedding.

---

# 8. Multimodal fusion — `vla/fusion/`

This package combines the outputs from all modality encoders.

### `feature_projection.py`

Maps the outputs of different encoders into compatible feature dimensions.

For example:
- DINOv2 features.
- GPT-2 Medium features.
- PointPillars/BEV features.
- Vehicle-state features.

This is important because these encoders do not naturally produce identical feature dimensions.

### `cross_attention.py`

Implements cross-attention between modalities.

It allows the model to learn relationships between:
- Visual surroundings.
- Navigation instructions.
- LiDAR spatial information.
- Vehicle-state information.

### `multimodal_fusion.py`

Combines all projected modality features into a shared multimodal representation.

This becomes the contextual input to the temporal action prediction system.

---

# 9. Temporal action prediction — `vla/temporal/`

This package models future driving actions over time.

### `temporal_transformer.py`

Implements a separate GPT-style temporal Transformer.

Responsibilities:
- Process fused observation features.
- Model temporal dependencies.
- Generate representations for future prediction steps.
- Support causal attention where appropriate.

This is a separate, smaller Transformer designed for action prediction. It is not another copy of GPT-2 Medium.

### `positional_encoding.py`

Implements temporal positional embeddings.

It allows the model to distinguish between different future prediction steps.

### `action_sequence_model.py`

Connects the temporal Transformer to the action-prediction pipeline.

It prepares the temporal features that will be passed to the CVAE and action head.

---

# 10. Conditional VAE — `vla/cvae/`

The CVAE allows the model to represent multiple plausible future driving behaviours under the same observation.

### `encoder.py`

Implements the CVAE recognition network:

`q(z | c, A)`

Inputs:
- Fused observation context `c`.
- Ground-truth action sequence `A`.

Outputs:
- Latent distribution mean.
- Latent distribution variance or log variance.

This recognition network is used during training because the ground-truth future action sequence is available.

### `prior.py`

Implements the conditional prior:

`p(z | c)`

It estimates the latent distribution from the observation context alone.

It is used during inference because future ground-truth actions are not available.

### `decoder.py`

Implements the conditional action decoder.

Inputs:
- Fused observation context.
- Sampled latent variable.

Output:
- Predicted future action sequence.

### `latent_sampler.py`

Samples latent variables using the reparameterization trick.

### `cvae_model.py`

Combines:
- Recognition network.
- Conditional prior.
- Latent sampling.
- Conditional decoder.

It manages the complete CVAE forward pass for both training and inference.

---

# 11. Action prediction — `vla/heads/`

### `action_head.py`

Produces the final model output.

The output contains:

- Steering-angle predictions: 64 values.
- Longitudinal-velocity predictions: 64 values.

Final output:

`[B, 64, 2]`

Each prediction row represents:

`[steering_angle, longitudinal_velocity]`

It should also handle:
- Output normalization and denormalization.
- Configured control limits.
- Output shape validation.

The model's raw predictions are not sent directly to a physical controller. Module 3 will handle command validation and safety filtering.

---

# 12. Loss functions — `vla/losses/`

### `action_loss.py`

Calculates the difference between predicted and ground-truth steering and velocity sequences.

Start with Huber loss or Smooth L1 loss.

The steering and velocity losses should be configurable and separately measurable.

### `kl_loss.py`

Calculates the KL divergence between:

`q(z | c, A)` and `p(z | c)`

This regularizes the latent representation.

### `total_loss.py`

Combines the training losses.

Initial objective:

`L_total = L_action + β × L_KL`

Additional smoothness or control-related losses can be introduced after the baseline model is working.

---

# 13. Complete model integration — `vla/model/`

### `vla_model.py`

This is the main model implementation.

It connects all components in the following order:

1. Camera input → DINOv2.
2. Language input → GPT-2 Medium.
3. LiDAR input → PointPillars.
4. LiDAR spatial features → BEV representation.
5. Vehicle state → MLP encoder.
6. All modality features → Feature projection.
7. Projected features → Cross-attention fusion.
8. Fused representation → Temporal Transformer.
9. Temporal representation → CVAE.
10. CVAE decoder → Action head.
11. Action head → 64 steering and 64 velocity predictions.

This file defines the complete forward pass.

### `model_factory.py`

Responsible for:
- Reading model configuration.
- Initializing the selected encoders.
- Creating fusion modules.
- Initializing the temporal Transformer.
- Initializing the CVAE.
- Building the final VLA model.

This keeps model initialization separate from training logic.

---

# 14. Training implementation — `training/`

### `trainer.py`

Contains the main training loop.

It should:
- Load training and validation batches.
- Perform forward propagation.
- Calculate losses.
- Perform backpropagation.
- Update model parameters.
- Track training and validation losses.
- Save checkpoints.
- Handle mixed precision and gradient accumulation.

### `optimizer.py`

Initializes the optimizer.

AdamW is a reasonable starting choice.

It should support different learning rates for newly initialized modules and any pretrained modules that are later fine-tuned.

### `scheduler.py`

Implements learning-rate scheduling.

Possible options:
- Cosine decay.
- Linear warm-up.
- Reduce-on-plateau.

### `checkpoint.py`

Handles:
- Saving model weights.
- Saving optimizer state.
- Saving scheduler state.
- Saving epoch information.
- Resuming interrupted training.

### `logger.py`

Records:
- Training loss.
- Validation loss.
- Action prediction loss.
- KL divergence.
- Learning rate.
- GPU memory usage.
- Training duration.

TensorBoard or another experiment logger can be used.

### `early_stopping.py`

Stops training when the selected validation metric stops improving for the configured patience period.

---

# 15. Evaluation — `evaluation/`

### `action_metrics.py`

Evaluates the predicted control sequences.

Metrics:
- Steering-angle MAE.
- Steering-angle RMSE.
- Velocity MAE.
- Velocity RMSE.
- Combined action error.

### `trajectory_metrics.py`

Converts predicted steering and velocity sequences into vehicle motion using the same Ackermann vehicle dynamics model used in the benchmark.

It calculates:
- Average Displacement Error (ADE).
- Final Displacement Error (FDE).
- Heading error.
- Endpoint error.

### `control_metrics.py`

Evaluates control behaviour.

Potential metrics:
- Steering smoothness.
- Velocity smoothness.
- Acceleration.
- Jerk.
- Control constraint violations.

### `latency_metrics.py`

Measures:
- Preprocessing latency.
- Model inference latency.
- End-to-end prediction latency.
- GPU memory usage.

### `evaluation_runner.py`

Runs the evaluation pipeline on the selected test samples and aggregates the results.

### `visualization.py`

Generates:
- Predicted versus ground-truth steering plots.
- Predicted versus ground-truth velocity plots.
- Reconstructed vehicle paths.
- Error distributions.
- Training curves.

---

# 16. Alpamayo benchmarking — `benchmark/`

The purpose of this package is to compare our prototype with NVIDIA Alpamayo 2 Edge under a common evaluation protocol.

### `benchmark/README.md`

Documents:
- Benchmark objectives.
- Model versions.
- Hardware used.
- Dataset samples.
- Input observation protocol.
- Evaluation metrics.
- Coordinate conventions.
- Known limitations.

### `benchmark/alpamayo/alpamayo_loader.py`

Loads the pretrained NVIDIA Alpamayo 2 Edge model.

Checkpoint:

`nvidia/Alpamayo2-Edge`

### `alpamayo_preprocessor.py`

Prepares observations in the format expected by Alpamayo.

It handles:
- Camera selection.
- Image resizing and normalization.
- Temporal frame selection.
- Ego-motion history.
- Navigation instructions.
- Required input formatting.

### `alpamayo_inference.py`

Runs inference using the pretrained Alpamayo model.

It should save:
- Predicted future poses.
- Inference latency.
- Memory consumption.
- Sample identifiers.
- Model configuration.

### `alpamayo_adapter.py`

Converts Alpamayo's pose predictions into the common evaluation representation.

Our model predicts steering and velocity, while Alpamayo predicts future poses. Therefore, we must convert our predicted controls into vehicle poses through the same Ackermann vehicle dynamics model before comparing their results.

### `benchmark/common/sample_matching.py`

Ensures both models are evaluated on exactly the same held-out samples.

### `coordinate_conversion.py`

Handles coordinate-frame conversions and consistent units.

### `ackermann_dynamics.py`

Implements the Ackermann vehicle motion model.

It converts:

- Steering angle.
- Longitudinal velocity.
- Prediction time interval.

Into:

- Future vehicle position.
- Future heading.
- Future motion.

The same vehicle geometry and dynamics assumptions must be applied consistently when evaluating both models.

### `benchmark_protocol.py`

Defines the shared evaluation protocol.

It specifies:
- Input observations.
- Observation timestamps.
- Prediction horizon.
- Coordinate frames.
- Vehicle dynamics assumptions.
- Evaluation metrics.
- Timing measurement method.

### `run_benchmark.py`

Runs both models on the same samples and collects their predictions and performance measurements.

### `generate_report.py`

Generates comparison tables, plots and benchmark reports.

Possible comparison metrics:
- ADE.
- FDE.
- Heading error.
- Inference latency.
- GPU memory usage.
- Control smoothness, where applicable.

The report must contain actual measured results only. No estimated or fabricated performance numbers.

---

# 17. Inference implementation — `inference/`

### `predictor.py`

Loads the trained VLA model and provides a clean prediction interface.

### `observation_adapter.py`

Accepts an observation and prepares the required inputs for the model.

It will eventually make integration with Module 3 easier.

### `action_decoder.py`

Converts model outputs into the agreed steering-angle and longitudinal-velocity representation.

### `inference_config.py`

Defines inference settings:
- Checkpoint location.
- Device.
- Precision.
- Batch size.
- Number of action candidates.
- Prediction frequency.

---

# 18. Checkpoints and results

### `checkpoints/README.md`

Documents where model checkpoints are stored and how to load them.

Actual checkpoint files should not be committed to GitHub.

### `results/README.md`

Documents the experiment output structure.

### `results/training/`

Stores:
- Training logs.
- Validation logs.
- Loss curves.
- Experiment metadata.

### `results/evaluation/`

Stores:
- Evaluation metrics.
- Prediction errors.
- Test-set summaries.

### `results/benchmark/`

Stores:
- Our model's predictions.
- Alpamayo predictions.
- Common benchmark results.
- Comparison tables.

### `results/visualizations/`

Stores:
- Action prediction plots.
- Reconstructed driving paths.
- Error graphs.
- Other visual results.

---

# 19. Testing — `tests/`

Each major component should be tested independently before integration.

| Test file | What it verifies |
|---|---|
| `test_dataset.py` | Dataset loading and sample integrity |
| `test_preprocessing.py` | Correct preprocessing and tensor shapes |
| `test_vision_encoder.py` | DINOv2 loading and visual feature extraction |
| `test_language_encoder.py` | GPT-2 tokenization and language feature extraction |
| `test_lidar_encoder.py` | PointPillars input and output validity |
| `test_fusion.py` | Correct feature dimensions and cross-attention |
| `test_temporal_transformer.py` | Temporal sequence processing |
| `test_cvae.py` | Latent distribution, sampling and decoding |
| `test_action_output.py` | Correct `[B,64,2]` action output and limits |
| `test_full_model.py` | Complete model forward pass |

---

# 20. Overall architecture flow

```text
                  INPUT OBSERVATIONS
                          |
       +------------------+------------------+
       |                  |                  |
    CAMERAS             LiDAR          LANGUAGE / NAV
       |                  |                  |
       v                  v                  v
    DINOv2            PointPillars         GPT-2
   ViT-B/14               |               Medium
       |                  v                  |
       |                 BEV                 |
       |                  |                  |
       +------------------+------------------+
                          |
                   VEHICLE STATE
                          |
                     MLP ENCODER
                          |
                          v
                 FEATURE PROJECTION
                          |
                          v
                 CROSS-ATTENTION
                          |
                          v
                MULTIMODAL FUSION
                          |
                          v
               TEMPORAL TRANSFORMER
                          |
                          v
                        CVAE
                          |
                          v
                    ACTION HEAD
                          |
                          v
               PREDICTED ACTION SEQUENCE
                          |
                +---------+---------+
                |                   |
                v                   v
          64 STEERING ANGLES   64 VELOCITIES
                |                   |
                +---------+---------+
                          |
                          v
                 FINAL OUTPUT
                    [B, 64, 2]
```

---

# 21. Development order — how we should actually build it

We should not implement all these files simultaneously. The directory structure is the final organization; development should happen in small, testable stages.

| Stage | Files to develop | Objective |
|---|---|---|
| 1. Project setup | Root files, configs, README | Establish the environment and configuration |
| 2. Dataset inspection | `download_dataset.py`, `inspect_dataset.py` | Understand the actual dataset structure |
| 3. Data pipeline | `vla/data/`, `prepare_dataset.py` | Load and preprocess all modalities |
| 4. Vision branch | `vision_encoder.py` | Extract DINOv2 features |
| 5. Language branch | `language_encoder.py` | Extract GPT-2 Medium features |
| 6. LiDAR branch | `lidar_encoder.py`, `bev_encoder.py` | Generate spatial LiDAR features |
| 7. State branch | `vehicle_state_encoder.py` | Encode vehicle-state inputs |
| 8. Fusion | `vla/fusion/` | Combine all modalities |
| 9. Temporal model | `vla/temporal/` | Model future action sequences |
| 10. Deterministic baseline | `action_head.py`, `vla_model.py` | First working steering/velocity predictor |
| 11. CVAE | `vla/cvae/`, `vla/losses/` | Add multimodal future action generation |
| 12. Training | `training/`, `scripts/train.py` | Train and save the model |
| 13. Evaluation | `evaluation/`, `scripts/evaluate.py` | Measure actual model performance |
| 14. Alpamayo benchmark | `benchmark/` | Compare on common held-out samples |
| 15. Inference packaging | `inference/`, Dockerfile | Prepare the model for Module 3 integration |

---

# 22. Important implementation decisions

1. **Start with a deterministic baseline.** First make the complete DINOv2 + GPT-2 + PointPillars + fusion + temporal Transformer pipeline predict the 64 × 2 action sequence. Add the CVAE after the baseline works.

2. **Freeze pretrained encoders initially.** DINOv2 and GPT-2 Medium should initially remain frozen. Train the feature projections, fusion, temporal Transformer, CVAE and action head first. Fine-tuning can be considered after measuring GPU memory and validation performance.

3. **Do not confuse BEV with an encoder.** PointPillars extracts spatial features, while BEV provides a common spatial representation. Camera-to-BEV alignment requires appropriate camera calibration and geometry.

4. **Keep the two Transformers separate.** GPT-2 Medium encodes navigation language. The smaller temporal Transformer models future driving actions.

5. **Respect the CVAE training/inference difference.** During training, the recognition network can use ground-truth actions. During inference, the conditional prior must generate latent variables using observation context alone.

6. **Use consistent timestamps.** Camera, LiDAR, vehicle-state and action data must be synchronized. Incorrect synchronization can undermine the entire training process.

7. **Define the action representation before training.** Fix the steering convention, units, velocity units, prediction interval, vehicle geometry and control limits.

8. **Make the Alpamayo comparison fair.** Use the same held-out observations and evaluation conditions. Since the models produce different output representations, convert their predictions into a common vehicle-motion representation before comparing them.

9. **Do not commit datasets or large checkpoints.** Keep them in external storage and document their locations and versions.

10. **Keep Module 1 independent of Module 3.** Module 1 should expose a clean model-loading and prediction interface. ROS 2 integration, command limiting, emergency stopping and closed-loop execution belong primarily to Module 3.

---

## Final objective of Module 1

At the end of Module 1, we should have:

- A working multimodal VLA architecture.
- DINOv2-based visual feature extraction.
- GPT-2 Medium-based language understanding.
- PointPillars-based LiDAR feature extraction.
- BEV spatial representation.
- Vehicle-state encoding.
- Cross-attention multimodal fusion.
- Temporal action prediction.
- CVAE-based conditional action generation.
- A final 64-step steering-angle and velocity output.
- A reproducible training pipeline.
- Evaluation results on held-out data.
- A benchmark against NVIDIA Alpamayo 2 Edge.
- A documented model checkpoint and inference interface ready for Module 3.

**The key principle:** We are building our own smaller prototype VLA architecture using pretrained encoders and our own fusion, temporal prediction and action-generation pipeline. We are not claiming to reproduce or retrain NVIDIA Alpamayo. We will implement, train, evaluate and benchmark our own model.
