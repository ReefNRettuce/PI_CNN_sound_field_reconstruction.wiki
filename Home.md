# PICNN Sound Field Reconstruction

A Physics-Informed Convolutional Neural Network for reconstructing 2D acoustic pressure fields from sparse microphone measurements. The purpose of this is to learn. This is essentially a copy of the paper PHYSICS-INFORMED CONVOLUTIONAL NEURAL NETWORK WITH BICUBIC SPLINE
INTERPOLATION FOR SOUND FIELD ESTIMATION. 

## Table of Contents

- [Overview](#overview)
- [Theory](#theory)
  - [Problem Statement](#problem-statement)
  - [Helmholtz Equation](#helmholtz-equation)
  - [Bicubic Spline Integration](#bicubic-spline-integration)
- [Architecture](#architecture)
  - [Network Structure](#network-structure)
  - [8-Channel Output](#8-channel-output)
  - [Partial Convolutions](#partial-convolutions)
- [Data Generation](#data-generation)
  - [MATLAB PDE Toolbox](#matlab-pde-toolbox)
  - [Source Positioning](#source-positioning)
  - [Normalization](#normalization)
- [Training](#training)
  - [Loss Function](#loss-function)
  - [Physics Weight Scheduling](#physics-weight-scheduling)
  - [Preventing Mode Collapse](#preventing-mode-collapse)
- [Results](#results)
  - [Quantitative Metrics](#quantitative-metrics)
  - [Spatial Analysis](#spatial-analysis)
- [Usage](#usage)
  - [Requirements](#requirements)
  - [Training](#training-1)
  - [Evaluation](#evaluation)
- [Lessons Learned](#lessons-learned)
- [Future Work](#future-work)
- [References](#references)

---

## Overview

This project implements a Physics-Informed CNN (PICNN) for sound field reconstruction based on [[Kazuhide et al. (2022)](https://arxiv.org/abs/2207.10937). Given sparse pressure measurements from only 16 microphones arranged in a 4×4 grid, the network reconstructs the full 2D pressure field across a 3m × 3m room at 300 Hz.

**Key Features:**
- Reconstructs complex-valued pressure fields (real + imaginary)
- Enforces the Helmholtz equation as a physics constraint
- Uses bicubic spline interpolation for analytical derivative computation
- Achieves 35+ dB PSNR on test data

---

## Theory

### Problem Statement

Given sparse measurements $p(x_i, y_i)$ at $N$ sensor locations, reconstruct the full pressure field $p(x, y)$ over the entire domain $\Omega$.

**Constraints:**
- Frequency: 300 Hz (single frequency, steady-state)
- Room size: 3m × 3m
- Grid resolution: 32 × 32
- Sensors: 16 (4×4 evenly spaced)

### Helmholtz Equation

In source-free regions, acoustic pressure satisfies the Helmholtz equation:

$$\nabla^2 p + k^2 p = 0$$

Where:
- $\nabla^2 = \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}$ is the Laplacian
- $k = \frac{2\pi f}{c}$ is the wavenumber
- $f = 300$ Hz is frequency
- $c = 343$ m/s is sound speed

For our parameters: $k \approx 5.5$ rad/m

### Bicubic Spline Integration

Following Koyama's approach, we compute the physics loss by:

1. **Constructing the Q matrix** at each grid patch using pressure values and derivatives at the four corners
2. **Transforming to polynomial coefficients** via $A = M \cdot Q \cdot M^T$
3. **Analytically integrating** the squared Helmholtz residual using pre-computed C matrices

The Q matrix structure:
```
Q = | p_00      p_01      ∂p/∂y_00·l      ∂p/∂y_01·l     |
    | p_10      p_11      ∂p/∂y_10·l      ∂p/∂y_11·l     |
    | ∂p/∂x_00·l   ∂p/∂x_01·l   ∂²p/∂x∂y_00·l²   ∂²p/∂x∂y_01·l² |
    | ∂p/∂x_10·l   ∂p/∂x_11·l   ∂²p/∂x∂y_10·l²   ∂²p/∂x∂y_11·l² |
```

Where $l$ is the grid spacing (3.0/31 ≈ 0.097m).

---

## Architecture

### Network Structure

We use a U-Net architecture with the following encoder progression:
```
Input (2ch) → 8 → 16 → 32 → 64 → 128 → 64 → 32 → 16 → 8 → Output (8ch)
```

**Model Specifications:**
- Parameters: ~600K
- Encoder levels: 4
- Activation: LeakyReLU(0.2)
- Normalization: BatchNorm2d
- Regularization: Dropout2d(0.1) in decoder

### 8-Channel Output

The network outputs 8 channels representing:

| Channel | Description |
|---------|-------------|
| 0 | Real pressure $p_r$ |
| 1 | $\partial p_r / \partial x$ |
| 2 | $\partial p_r / \partial y$ |
| 3 | $\partial^2 p_r / \partial x \partial y$ |
| 4 | Imaginary pressure $p_i$ |
| 5 | $\partial p_i / \partial x$ |
| 6 | $\partial p_i / \partial y$ |
| 7 | $\partial^2 p_i / \partial x \partial y$ |

This structure enables the Helmholtz loss to be computed using bicubic interpolation (referred to as bicubic spline interpolation, however it is bicubic interpolation).

### Partial Convolutions

The network uses partial convolutions to handle sparse input. The mask indicating sensor positions propagates through the network, ensuring the convolution only considers valid (measured) pixels.

---

## Data Generation

### MATLAB PDE Toolbox

Training data is generated using MATLAB's PDE Toolbox to solve the Helmholtz equation via finite element methods:
```matlab
function [u_grid, X, Y] = Helmholtz_Solver(source_x, source_y, freq, c, room_length, room_width, grid_size)
    % Creates PDE model and solves -∇²u - k²u = f
    % with absorbing boundary conditions
end
```

### Source Positioning

**Critical:** Sources must be placed **outside** the measurement region to ensure the Helmholtz equation $\nabla^2 p + k^2 p = 0$ holds throughout the domain.

Source placement strategy:
- 4 sides of the room
- 4 distances from edge: 0.5m, 1.0m, 1.5m, 2.0m outside
- Multiple positions along each side
- Total: ~1000 training samples

### Normalization

All data is normalized to [-1, 1]:
```python
scale_factor = max(|real|.max(), |imag|.max())
normalized_field = field / scale_factor
```

This is essential for training stability — without it, physics loss can reach billions.(Originally without this the physics loss was around 6 billion). 

---

## Training

### Loss Function

Total loss combines data fidelity and physics constraint:

$$\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda \cdot \mathcal{L}_{physics}$$

Where:
- $\mathcal{L}_{data}$ = MSE between predicted and ground truth pressure
- $\mathcal{L}_{physics}$ = Integrated Helmholtz residual
- $\lambda$ = Physics weight (scheduled)

### Physics Weight Scheduling

To prevent mode collapse, we use a logarithmic ramp:
```python
if epoch < 50:
    lambda = 0.0  # Data-only training
elif epoch < 500:
    progress = (epoch - 50) / 450
    lambda = 10 ** (-7 + 4 * progress)  # Ramp from 1e-7 to 1e-3 (Initially this started as 1e-9 but then I experimented. 1e-7 is a good middle ground. 1e-6 is too fast. 1e-9 is too slow.)
else:
    lambda = 1e-3
```

### Preventing Mode Collapse

Mode collapse occurs when the network outputs nearly identical fields for all inputs. Prevention strategies:

1. **Gradual physics introduction** — Start with data-only training
2. **Save data-only checkpoint** — At epoch 50, before physics kicks in
3. **Monitor output variance** — If variance across samples drops near zero, collapse has occurred
4. **Reduce model capacity** — Smaller models are less prone to collapse with limited data

**Detecting collapse:**
```python
# Check if outputs vary across samples
stacked_outputs = np.stack([model(x) for x in samples])
if np.var(stacked_outputs) < 0.001:
    print("WARNING: Mode collapse detected!")
```

---

## Results

### Quantitative Metrics

| Metric | Value |
|--------|-------|
| Mean PSNR (Magnitude) | 35.29 dB |
| Mean PSNR (Real) | 36.77 dB |
| Mean NMSE | -12.28 dB |
| Min PSNR | ~30 dB |
| Max PSNR | ~44 dB |

### Spatial Analysis

Reconstruction quality varies with source position:

| Source Location | PSNR |
|-----------------|------|
| Room corners (far) | 44+ dB |
| Room edges (mid) | 32-36 dB |
| Near room center | 30-32 dB |

**Physical interpretation:** Distant sources produce more planar wavefronts that are easier to reconstruct from sparse measurements. Nearby sources produce highly curved wavefronts requiring more spatial information.

---

## Usage

### Requirements
```
torch>=1.9.0
numpy
scipy
matplotlib
pandas
```

For data generation:
- MATLAB R2020a+ with PDE Toolbox

### Training
```bash
python train_v3a.py
```

**Configuration (in script):**
```python
EXPERIMENT_NAME = "V3a_a_0_001"
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
MAX_EPOCHS = 5000
PATIENCE = 200
```

### Evaluation
```bash
python analyze_full_v3a.py
```

Outputs:
- `reconstruction_report.csv` — Per-sample metrics
- `psnr_histogram.png` — Distribution of reconstruction quality
- `spatial_analysis.png` — PSNR vs source position
- `sample_reconstructions.png` — Visual examples

---

## Lessons Learned

### Debugging the Helmholtz Loss

| Issue | Symptom | Fix |
|-------|---------|-----|
| Missing derivative scaling | 2D plane wave loss ~9000 | Multiply derivatives by $l$ and $l^2$ in Q matrix |
| Wrong M matrix signs | Huge residuals | Use standard Hermite basis: `[[1,0,0,0], [0,0,1,0], [-3,3,-2,-1], [2,-2,1,1]]` |
| Negative physics loss | Loss goes to -millions | Take `torch.abs()` of final integral |
| Data inside source region | Exploding gradients | Place sources **outside** measurement domain |
| Poor normalization | Physics loss in billions | Normalize to [-1, 1] |

### Training Stability

1. **Always save checkpoints** — Every 500 epochs and before physics introduction
2. **Log everything** — Write train/val loss, physics loss, data loss, lambda to file
3. **Plot multiple loss curves** — Total, data, physics, and log-scale
4. **Monitor for collapse** — Check output variance regularly

---

## Future Work

### PINO for Ultrasound Imaging

The next phase extends this work to ultrasound using Physics-Informed Neural Operators (PINO):

**Challenges:**
- Time-domain wave equation (not steady-state Helmholtz)
- Broadband pulses (not single frequency)
- Sources within imaging region
- Inverse problem: recover sound speed map $c(x,y)$

**Approach:**
- Use Fourier Neural Operator (FNO) as backbone
- Physics loss enforces wave equation during training
- Inference is just tensor operations (FPGA-friendly)
- Deploy on Xilinx Kria KV260 SoC

**Why PINO is suitable:**
- Learns solution operators that generalize across PDE instances
- Truncated Fourier modes (8-20) make FFT tractable
- Physics constraint only needed at training time
- Standard Xilinx FFT IP cores available for deployment

---

## References

1. Shigemi, Kazuhide, Shoichi Koyama, Tomohiko Nakamura, and Hiroshi Saruwatari. “Physics-Informed Convolutional Neural Network with Bicubic Spline Interpolation for Sound Field Estimation.” arXiv:2207.10937. Preprint, arXiv, July 22, 2022. https://doi.org/10.48550/arXiv.2207.10937.

2. Koyama, S., Amengual Garí, S. V., Daudet, L., & Saruwatari, H. (2022). *Physics-informed neural network for acoustic field reconstruction*. arXiv:2110.04178

3. Li, Z., et al. (2023). *Physics-Informed Neural Operator for Learning Partial Differential Equations*. arXiv:2111.03794

4. Lluís, F., et al. (2020). *Sound field reconstruction in rooms: Inpainting meets super-resolution*. JASA.

5. Bhatia, D., et al. *FPGA-Accelerated CNN Reconstruction for Low-Power Sparse-Array Ultrasound Imaging*.

6. Numerical Recipes the art of scientific computing 3rd edition Press H. William.

7. I acknowledge the use of Claude (Anthropic) for code debugging, implementation guidance, and technical discussion. S



---

## License

MIT License

## Citation
```bibtex
@misc{picnn_sound_field,
  author = {Leife Francisco},
  title = {PICNN Sound Field Reconstruction copied from source 1},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/ReefNRettuce/PI_CNN_sound_field_reconstruction}
}
```