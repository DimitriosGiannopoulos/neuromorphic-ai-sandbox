# 🧠 Neuromorphic AI Sandbox: Spiking Neural Networks (SNNs)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Research: SNN](https://img.shields.io/badge/Research-Spiking_Neural_Networks-purple.svg)](#)

A research sandbox for simulating Spiking Neural Networks (SNNs) and neuromorphic temporal dynamics in PyTorch. Designed for spatio-temporal pattern processing, event-driven computation, and biologically inspired AI modeling.

---

## 🔬 Scientific & Architectural Overview

Spiking Neural Networks represent the third generation of neural networks. Unlike traditional artificial neural networks (ANNs) that communicate via continuous activation values, SNNs communicate through discrete binary events (spikes) across temporal windows.

### Leaky Integrate-and-Fire (LIF) Neuron Model

The core spiking dynamics follow the discretized Leaky Integrate-and-Fire formulation:

$$U[t] = \beta \cdot U[t-1] + W \cdot X[t]$$

$$S[t] = \Theta(U[t] - U_{thresh})$$

$$U_{reset}[t] = U[t] \cdot (1 - S[t])$$

* **$U[t]$**: Membrane potential at time step $t$
* **$\beta$**: Membrane decay parameter ($0 < \beta < 1$)
* **$S[t]$**: Binary output spike ($1$ if triggered, $0$ otherwise)
* **$\Theta$**: Heaviside step function

---

## 🏗️ SNN Pipeline Architecture

```text
 [Spatio-Temporal Input Data] 
               │
               ▼
   [Layer 1: Linear + LIF] ──► Spikes (S1)
               │
               ▼
   [Layer 2: Linear + LIF] ──► Spikes (S2)
               │
               ▼
 [Temporal Spike Accumulator] ──► Output Spike Density Matrix
```

---

## ⚡ Features

* **Custom PyTorch LIF Module**: Built from first principles to ensure custom gradient flow and full integration with PyTorch autograd.
* **Temporal Pattern Processing**: Dynamic evaluation across configurable time steps ($T$).
* **Event-Driven Efficiency**: Sparse temporal activation modeling mimicking biological brain behavior.
* **Modular Research Core**: Easy integration with datasets like N-MNIST or custom event-based vision outputs.

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install requirements:

```bash
git clone [https://github.com/DimitriosGiannopoulos/neuromorphic-ai-sandbox.git](https://github.com/DimitriosGiannopoulos/neuromorphic-ai-sandbox.git)
cd neuromorphic-ai-sandbox
pip install -r requirements.txt
```

### 2. Run Simulation

Execute the baseline LIF network simulation:

```bash
python snn_model.py
```

### 3. Expected Output

```text
[+] Initializing Neuromorphic SNN Architecture...
[+] Running Simulation on device: cpu
[✓] Simulation Completed successfully!
[📊] Output Spike Tensor Shape: torch.Size([8, 20, 10])
[⚡] Total Generated Spikes Across Time Windows: 142
```

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for details.
