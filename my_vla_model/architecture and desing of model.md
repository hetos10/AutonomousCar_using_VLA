# MY VLA
## Module 1 — Architecture Design and Research Documentation

**Project:** Multimodal Vision-Language-Action Model for Autonomous Driving  
**Version:** 1.0 — Proposed Prototype Architecture  
**Target simulation:** NVIDIA Isaac Sim  
**Vehicle type:** Ackermann steering autonomous vehicle  
**Dataset:** NVIDIA PhysicalAI-Autonomous-Vehicles  
**Prediction horizon:** 64 future action steps

---

# 1. Project Overview

The objective of this project is to develop a self-designed, prototype-level Vision-Language-Action (VLA) model for autonomous vehicle navigation.

The model will combine visual perception, natural-language understanding, LiDAR-based obstacle perception, multimodal feature fusion, temporal action prediction and conditional decision modelling.

Unlike a conventional vision-based driving model, the proposed architecture will use multiple sensor modalities:

- Camera images for visual scene understanding.
- LiDAR point clouds for spatial perception and obstacle avoidance.
- Natural-language instructions for high-level navigation intent.
- Vehicle-state information for understanding the vehicle's current motion.

The model will process these inputs and predict a sequence of 64 future Ackermann driving actions.

The intended output at every future step will contain:

1. Steering angle.
2. Longitudinal velocity.

The overall objective is to build a compact but modular VLA prototype that can be trained on the NVIDIA PhysicalAI-Autonomous-Vehicles dataset and subsequently deployed in an Isaac Sim autonomous-driving environment.

---

# 2. Selected Model Architecture

The following components have been selected for the first prototype.

| Component | Selected architecture | Purpose |
|---|---|---|
| Vision encoder | DINOv2 ViT-B/14 | Camera feature extraction |
| Language backbone | GPT-2 Medium (355M nominal) | Navigation instruction understanding |
| LiDAR encoder | PointPillars | Point-cloud feature extraction |
| Spatial representation | Bird's-Eye View (BEV) | Obstacle and spatial representation |
| Multimodal fusion | Feature projection + Cross-Attention | Multimodal feature integration |
| Temporal action prediction | GPT-style Transformer | Future action sequence prediction |
| Decision modelling | Conditional VAE (CVAE) | Conditional multimodal decision modelling |
| Output representation | 64 × 2 continuous control sequence | Steering angle and velocity |

The proposed architecture is inspired by established research papers, but the complete combination is our own implementation design. It is not a reproduction of any single existing VLA model.

---

# 3. Individual Model Architectures and Research Papers

## 3.1 DINOv2 ViT-B/14 — Vision Encoder

**Selected model:** DINOv2 ViT-Base/14  
**Model checkpoint:** facebook/dinov2-base  
**Architecture:** Vision Transformer (ViT)  
**Parameters:** Approximately 86 million  
**Embedding dimension:** 768  
**Transformer layers:** 12

### Purpose in My VLA

DINOv2 will serve as the primary camera vision encoder.

It will extract visual representations from camera frames, capturing useful information about:

- Road structure and geometry.
- Vehicles and pedestrians.
- Traffic signs and signals.
- Lane markings.
- Roadside objects.
- General environmental context.

The pretrained DINOv2 backbone will initially be frozen, with its visual features passed through a projection layer before multimodal fusion.

### Working principle

1. Camera images are resized and normalized.
2. Images are divided into fixed-size patches.
3. Patch embeddings are generated.
4. Positional embeddings are added.
5. The Vision Transformer processes the patch sequence through self-attention blocks.
6. The final patch-level and optionally global visual features are extracted.
7. These features are projected into the shared multimodal feature space.

### Research paper

**DINOv2: Learning Robust Visual Features without Supervision**

Authors: Maxime Oquab et al.  
Year: 2023

Paper:
https://arxiv.org/abs/2304.07193

Official GitHub:
https://github.com/facebookresearch/dinov2

Pretrained checkpoint:
https://huggingface.co/facebook/dinov2-base

Official documentation:
https://huggingface.co/docs/transformers/model_doc/dinov2

Additional paper:
https://arxiv.org/abs/2309.16588

### Important concepts to study

- Vision Transformer architecture.
- Patch embedding.
- Self-attention.
- Positional encoding.
- Self-supervised learning.
- Knowledge distillation.
- Feature extraction and representation learning.

---

## 3.2 GPT-2 Medium — Language Backbone

**Selected model:** GPT-2 Medium  
**Model checkpoint:** openai-community/gpt2-medium  
**Parameters:** Approximately 355 million  
**Transformer layers:** 24  
**Hidden dimension:** 1024  
**Attention heads:** 16  
**Context length:** 1024 tokens

### Purpose in My VLA

GPT-2 Medium will act as the language-processing backbone.

It will process navigation instructions and generate contextual language representations that can be integrated with visual and LiDAR features.

Example navigation instructions:

- Drive straight until the next intersection.
- Turn left after crossing the traffic signal.
- Avoid the vehicle obstructing the current lane.
- Reduce speed near pedestrians.
- Stop before the traffic signal.

### Working principle

1. Navigation instructions are tokenized using the GPT-2 tokenizer.
2. Token embeddings and positional information are generated.
3. The decoder-only Transformer processes the token sequence.
4. Contextual token representations are extracted.
5. A projection layer maps these representations into the multimodal fusion dimension.

For this project, GPT-2 will primarily provide language features. It will not independently generate the final steering and velocity sequence.

### Research paper

**Language Models are Unsupervised Multitask Learners**

Authors: Alec Radford et al.  
Year: 2019

Paper:
https://s10251.pcdn.co/pdf/2019-radford-gpt-2.pdf

Official GitHub:
https://github.com/openai/gpt-2

Pretrained checkpoint:
https://huggingface.co/openai-community/gpt2-medium

Hugging Face GPT-2 documentation:
https://huggingface.co/docs/transformers/model_doc/gpt2

### Important concepts to study

- Decoder-only Transformer.
- Causal self-attention.
- Byte-level Byte Pair Encoding (BPE).
- Token embeddings.
- Positional embeddings.
- Next-token prediction.
- Contextual language representations.

---

## 3.3 PointPillars — LiDAR Encoder

**Selected architecture:** PointPillars  
**Input:** LiDAR point cloud  
**Output:** Pillar features and BEV-oriented pseudo-image features.

### Purpose in My VLA

PointPillars will provide the LiDAR perception branch.

Camera images provide visual information, but LiDAR provides direct geometric measurements of the surrounding environment.

This branch is particularly important for obstacle awareness and spatial perception.

It will help the model understand:

- Nearby obstacle positions.
- Relative obstacle distances.
- Spatial distribution of objects.
- Free-space geometry.
- Roadside structures.
- Surrounding vehicle geometry.

### Working principle

1. Receive the LiDAR point cloud.
2. Divide the horizontal ground plane into a grid of vertical pillars.
3. Group points into their corresponding pillars.
4. Extract point features using a PointNet-style feature encoder.
5. Scatter the pillar features into a 2D pseudo-image.
6. Process the pseudo-image using a 2D convolutional backbone.
7. Produce spatial features suitable for BEV-based processing.

The original PointPillars architecture includes a 3D object-detection head. For My VLA, we will primarily use its pillar feature extraction and BEV feature generation stages. An auxiliary detection head can be added if useful labels are available.

### Research paper

**PointPillars: Fast Encoders for Object Detection From Point Clouds**

Authors: Alex H. Lang et al.  
Conference: IEEE/CVF CVPR 2019

Paper:
https://openaccess.thecvf.com/content_CVPR_2019/papers/Lang_PointPillars_Fast_Encoders_for_Object_Detection_From_Point_Clouds_CVPR_2019_paper.pdf

Official implementation reference:
https://github.com/open-mmlab/mmdetection3d

### Important concepts to study

- Point cloud processing.
- Voxelization and pillarization.
- PointNet.
- Feature encoding.
- BEV pseudo-image generation.
- Sparse spatial representations.
- 3D object detection.

---

## 3.4 BEV — Bird's-Eye View Representation

**Selected representation:** Bird's-Eye View (BEV)

BEV is not a standalone neural-network encoder. It is a spatial representation that allows the model to reason about the environment from a top-down perspective.

### Purpose in My VLA

The LiDAR branch will produce spatial features that can be represented in BEV.

This representation will be useful for:

- Obstacle localization.
- Spatial relationships.
- Free-space understanding.
- Obstacle avoidance.
- Camera-LiDAR feature integration.

### Research reference

**BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation**

Paper:
https://arxiv.org/abs/2205.13542

Official GitHub:
https://github.com/mit-han-lab/bevfusion

Research project:
https://hanlab.mit.edu/projects/bevfusion

### Concepts to study

- BEV feature maps.
- Camera-to-BEV transformation.
- LiDAR-to-BEV transformation.
- Sensor calibration.
- Spatial feature alignment.
- Multimodal sensor fusion.

Important: We are studying BEVFusion as a reference for sensor fusion. Our initial implementation will use DINOv2 and PointPillars, with our own feature-fusion module.

---

## 3.5 Multimodal Feature Fusion — Cross-Attention

### Purpose in My VLA

The three primary branches produce different types of representations:

- DINOv2: Visual features.
- GPT-2 Medium: Language features.
- PointPillars: LiDAR/BEV features.

These representations cannot simply be concatenated without addressing their dimensions, sequence structure and spatial alignment.

Therefore, we will introduce feature projection and multimodal fusion.

### Proposed working principle

1. Extract visual features from DINOv2.
2. Extract contextual language features from GPT-2.
3. Extract LiDAR/BEV features from PointPillars.
4. Project all feature representations into compatible embedding dimensions.
5. Use cross-attention to allow information exchange between modalities.
6. Integrate vehicle-state features.
7. Generate a fused multimodal representation.

The fused representation will serve as the context for future action prediction.

### Research foundation

**Attention Is All You Need**

Authors: Ashish Vaswani et al.  
Year: 2017

Paper:
https://arxiv.org/abs/1706.03762

### Concepts to study

- Query, Key and Value.
- Scaled dot-product attention.
- Multi-head attention.
- Cross-attention.
- Feature projection.
- Modality alignment.
- Positional encoding.

---

## 3.6 GPT-Style Temporal Action Transformer

### Purpose in My VLA

The language backbone and the action-prediction Transformer have different responsibilities.

GPT-2 Medium will extract language representations.

A separate GPT-style temporal Transformer will process the fused multimodal context and model dependencies across future action steps.

This action Transformer will predict a sequence of continuous vehicle controls rather than generating natural-language tokens.

### Working principle

1. Receive fused multimodal features.
2. Incorporate temporal and positional information.
3. Process the observation context using Transformer attention.
4. Model dependencies between future action steps.
5. Generate a 64-step action representation.
6. Pass the action representation through the conditional action-generation pathway.

The action Transformer can initially be smaller than GPT-2 Medium to keep the prototype computationally manageable.

### Research paper

**Attention Is All You Need**

https://arxiv.org/abs/1706.03762

### Concepts to study

- Transformer decoder.
- Temporal attention.
- Causal masking.
- Sequence modelling.
- Continuous regression heads.
- Temporal consistency.
- Action sequence prediction.

---

## 3.7 Conditional Variational Autoencoder (CVAE)

### Purpose in My VLA

A deterministic model may learn one dominant action sequence for a given observation.

However, driving situations can have multiple plausible future decisions.

For example, when approaching a slower vehicle, possible decisions could include:

- Reduce speed and follow.
- Brake and stop.
- Change lanes if the road and traffic conditions permit.

The CVAE will help model alternative plausible future action sequences conditioned on the current multimodal observation.

### Working principle

Let:

- c = fused observation context.
- A = ground-truth future action sequence.
- z = latent decision variable.

During training:

The recognition network estimates:

q(z | c, A)

The conditional prior estimates:

p(z | c)

The decoder models:

p(A | c, z)

During inference:

1. Receive the current observation context.
2. Sample a latent variable from the conditional prior.
3. Pass the latent variable and context into the action decoder.
4. Generate a plausible future action sequence.

The training-only recognition network can access ground-truth future actions. The inference network cannot.

### Research paper

**Learning Structured Output Representation Using Deep Conditional Generative Models**

Authors: Kihyuk Sohn, Honglak Lee and Xinchen Yan.  
Conference: NeurIPS 2015.

Paper:
https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf

Additional autonomous-driving trajectory prediction reference:

**Vehicle Trajectory Prediction Using Intention-Based Conditional Variational Autoencoder**

https://doi.org/10.1109/ITSC.2019.8917482

### Concepts to study

- Variational Autoencoder.
- Conditional VAE.
- Latent variables.
- Prior and posterior distributions.
- Reparameterization trick.
- KL divergence.
- Reconstruction loss.
- Multimodal prediction.

---

# 4. Combined My VLA Architecture

## 4.1 Overall Architecture

The following is the proposed architecture that we will implement in Module 1.

### Input layer

The model will receive four categories of input:

1. Camera observations.
2. LiDAR point clouds.
3. Natural-language navigation instructions.
4. Vehicle-state information.

### Encoder layer

**Camera branch:**

DINOv2 ViT-B/14 extracts visual features from camera images.

**LiDAR branch:**

PointPillars processes LiDAR point clouds and produces BEV-oriented spatial features.

**Language branch:**

GPT-2 Medium processes navigation instructions and produces contextual language representations.

**Vehicle-state branch:**

A lightweight state encoder processes available vehicle information, such as:

- Current velocity.
- Current steering angle.
- Yaw rate.
- Other available motion-state measurements.

### Fusion layer

The features from all four branches are projected into compatible dimensions.

A multimodal fusion module based on cross-attention integrates the representations.

The resulting fused representation contains information from:

- Visual perception.
- Language instructions.
- LiDAR spatial perception.
- Current vehicle state.

### Action prediction layer

A GPT-style temporal action Transformer processes the fused context and models future action dependencies.

The CVAE introduces conditional latent-variable modelling to represent alternative plausible driving decisions.

The action-generation pathway produces the future control sequence.

### Output layer

The final output consists of 64 future Ackermann control steps.

Each step contains:

- Steering angle.
- Longitudinal velocity.

---

## 4.2 Architecture Diagram

```text
                 MULTIMODAL INPUT
                         |
        +----------------+----------------+
        |                |                |
   Camera Images     LiDAR Data      Navigation Text
        |                |                |
        v                v                v
    DINOv2-B        PointPillars        GPT-2 Medium
        |                |                |
        v                v                v
   Visual Features   BEV Features    Language Features
        |                |                |
        +----------------+----------------+
                         |
                         |
               Vehicle State Encoder
                         |
                         v
              MULTIMODAL FEATURE FUSION
                Projection + Cross-Attention
                         |
                         v
             FUSED MULTIMODAL REPRESENTATION
                         |
                         v
             TEMPORAL ACTION TRANSFORMER
                         |
                         v
                 CONDITIONAL VAE
                         |
                         v
               ACTION GENERATION HEAD
                         |
                         v
              64-STEP ACKERMANN OUTPUT
                         |
               +---------+---------+
               |                   |
               v                   v
         Steering Angle       Velocity
             [64]                [64]
               |                   |
               +---------+---------+
                         |
                         v
              MODULE 3 AUTONOMY SYSTEM
                         |
                         v
               SAFETY / COMMAND LIMITS
                         |
                         v
                ACKERMANN CONTROLLER
                         |
                         v
                    ISAAC SIM
```

---

# 5. Action Output Representation

Since the autonomous vehicle in Isaac Sim uses Ackermann steering, the model will predict steering and velocity rather than directly predicting future poses.

For each future time step:

a(t) = [δ(t), v(t)]

Where:

- δ(t) = steering angle.
- v(t) = longitudinal velocity.

The complete output is:

Steering:

δ = [δ1, δ2, δ3, ..., δ64]

Velocity:

v = [v1, v2, v3, ..., v64]

Combined output:

A = [[δ1, v1],
     [δ2, v2],
     [δ3, v3],
       ...
     [δ64, v64]]

Expected tensor shape:

[B, 64, 2]

Where B represents batch size.

### Important implementation requirements

Before training, we must define:

- Steering-angle units (radians recommended internally).
- Whether steering represents the actual front-wheel angle or a normalized simulator command.
- Velocity units (m/s recommended).
- Velocity sign convention.
- Prediction time interval.
- Coordinate-frame conventions.
- Steering and velocity limits.
- Vehicle-specific acceleration and steering-rate limits.

The 64-step prediction horizon must be consistent between dataset labels, model training and Isaac Sim execution.

---

# 6. Proposed Training Strategy

The first version will use pretrained feature extractors and train the task-specific modules.

### Phase 1 — Dataset preparation

- Use NVIDIA PhysicalAI-Autonomous-Vehicles.
- Inspect the dataset schema and available sensor streams.
- Identify the required camera views.
- Extract LiDAR observations.
- Extract navigation instructions.
- Extract vehicle-state information.
- Construct synchronized observation windows.
- Generate the 64-step steering and velocity targets wherever valid ground-truth labels are available.

### Phase 2 — Pretrained feature extraction

Initially freeze:

- DINOv2 ViT-B/14.
- GPT-2 Medium.

Train or implement:

- PointPillars feature extraction.
- Modality projection layers.
- Vehicle-state encoder.
- Multimodal fusion module.

### Phase 3 — Deterministic action prediction baseline

Before adding the CVAE:

- Train the temporal action Transformer.
- Predict the 64-step steering and velocity sequence.
- Evaluate regression performance.
- Verify the output range and temporal consistency.

### Phase 4 — CVAE integration

- Add conditional prior network.
- Add training-only recognition network.
- Introduce latent-variable sampling.
- Condition the action-generation pathway on the latent variable.
- Train using reconstruction and KL-divergence objectives.

### Phase 5 — Fine-tuning

After the complete training pipeline works:

- Evaluate whether DINOv2 requires selective fine-tuning.
- Evaluate whether GPT-2 Medium requires selective fine-tuning.
- Compare frozen and fine-tuned configurations.
- Measure GPU memory and inference latency.

### Phase 6 — Evaluation

Evaluate:

- Steering prediction error.
- Velocity prediction error.
- Action sequence consistency.
- Trajectory reconstruction error.
- Collision-related performance.
- Inference latency.
- GPU memory consumption.

### Phase 7 — Integration with Module 3

The trained VLA will provide the future Ackermann control sequence to the autonomy module.

The downstream system will:

- Validate the predicted commands.
- Apply steering and velocity limits.
- Apply safety checks.
- Send appropriate commands to the Isaac Sim vehicle controller.

---

# 7. Benchmarking Against NVIDIA Alpamayo 2 Edge

The project will use NVIDIA Alpamayo 2 Edge as an external pretrained reference model.

Model:
https://huggingface.co/nvidia/Alpamayo2-Edge

Official GitHub:
https://github.com/NVIDIA/Alpamayo

Dataset:
https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles

### Benchmarking methodology

1. Use the same eligible dataset samples for both models.
2. Use matching observation timestamps and navigation instructions.
3. Maintain a consistent held-out evaluation split.
4. Generate predictions from both models.
5. Convert our predicted steering and velocity sequences through the same vehicle dynamics model to obtain future poses.
6. Compare both models against the same ground-truth future poses.
7. Record inference latency and GPU memory separately.

### Important distinction

Alpamayo predicts future vehicle poses, whereas our VLA predicts future steering-angle and velocity controls.

Therefore, the two output representations cannot be compared directly.

Our controls must first be rolled out through the corresponding Ackermann vehicle dynamics model to obtain predicted future poses.

Possible evaluation metrics:

- ADE (Average Displacement Error).
- FDE (Final Displacement Error).
- Heading error.
- Steering MAE.
- Velocity MAE.
- Collision rate in closed-loop simulation.
- Inference latency.
- GPU memory consumption.

We should also compare deterministic and CVAE versions of our own model to understand the contribution of conditional decision modelling.

---

# 8. Research Paper and Implementation Reference Index

| Component | Research paper / reference | Implementation |
|---|---|---|
| DINOv2 | https://arxiv.org/abs/2304.07193 | https://github.com/facebookresearch/dinov2 |
| GPT-2 | https://s10251.pcdn.co/pdf/2019-radford-gpt-2.pdf | https://github.com/openai/gpt-2 |
| PointPillars | https://openaccess.thecvf.com/content_CVPR_2019/papers/Lang_PointPillars_Fast_Encoders_for_Object_Detection_From_Point_Clouds_CVPR_2019_paper.pdf | https://github.com/open-mmlab/mmdetection3d |
| BEVFusion | https://arxiv.org/abs/2205.13542 | https://github.com/mit-han-lab/bevfusion |
| Transformer | https://arxiv.org/abs/1706.03762 | https://github.com/huggingface/transformers |
| CVAE | https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf | https://github.com/pyro-ppl/pyro |
| PhysicalAI Dataset | https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles | https://github.com/NVlabs/physical_ai_av |
| Alpamayo 2 Edge | https://huggingface.co/nvidia/Alpamayo2-Edge | https://github.com/NVIDIA/Alpamayo |

---

# 9. Important Implementation Considerations

The architecture described above is the intended prototype design. The following details must be finalized after inspecting the actual dataset and simulator interfaces.

1. Camera selection, resolution, calibration and sampling frequency.
2. LiDAR point-cloud format, coordinate frame and point density.
3. PointPillars BEV grid resolution and feature dimensions.
4. Multimodal feature dimensions and cross-attention structure.
5. Vehicle-state input features.
6. Temporal action Transformer size and decoding method.
7. CVAE latent dimension and prior/posterior architecture.
8. Exact 64-step sampling interval.
9. Steering-angle and velocity units and limits.
10. Training batch size, precision and GPU memory requirements.

### Compute strategy

The first prototype will prioritize manageable GPU requirements.

- Freeze DINOv2-B and GPT-2 Medium initially.
- Train lightweight projection and fusion modules.
- Use a compact temporal action Transformer.
- Train the CVAE and action-generation components.
- Measure memory usage before attempting backbone fine-tuning.

The complete system must be tested for memory consumption rather than assuming that the individual backbone sizes determine total GPU requirements.

### Safety consideration

Offline prediction accuracy does not establish safe autonomous driving. The VLA output must remain behind a downstream safety and vehicle-control layer. Closed-loop evaluation should include collision checks, command limits, emergency stopping and watchdog behaviour.

---

# 10. Final Architecture Summary

The proposed My VLA prototype will consist of:

**Vision:** DINOv2 ViT-B/14  
**Language:** GPT-2 Medium  
**LiDAR:** PointPillars  
**Spatial representation:** BEV  
**Fusion:** Feature projection and Cross-Attention  
**Temporal prediction:** GPT-style Transformer  
**Conditional decision modelling:** CVAE  
**Output:** 64 future steering angles and 64 future velocities.

The model will combine camera-based perception, LiDAR-based spatial understanding, natural-language navigation and vehicle-state information to predict a sequence of future Ackermann driving actions.

The architecture is designed to remain modular so that individual encoders, fusion methods and action-generation components can be evaluated and replaced independently in future experiments.

**End of Module 1 — My VLA Architecture Documentation**
