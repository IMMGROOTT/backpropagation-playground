# Backpropagation Playground

![Build and deploy](https://github.com/pixel-nandani/backpropagation-playground/actions/workflows/deploy.yml/badge.svg)
[![Live demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-22d3ee)](https://pixel-nandani.github.io/backpropagation-playground/)

**Practical 02 — Implementation of Backpropagation Neural Network**

An interactive educational lab for exploring forward propagation, manual backpropagation, gradient descent, and nonlinear classification. All model computations are implemented in plain TypeScript; no machine-learning library or backend.

## Aim

Implement a multilayer feedforward neural network trained using the chain rule, investigate the influence of activation functions and loss functions, verify its derivatives numerically, and demonstrate that a multilayer model learns XOR.

## Features

- Configurable 1–4 hidden layers, 1–16 units each; sigmoid output.
- Sigmoid, tanh, ReLU and leaky ReLU (configurable slope); BCE and MSE.
- Seeded Xavier, He and automatic initialization; SGD, mini-batch and full-batch training.
- Canvas animated network connections and selectable neurons; stored forward, backward and averaged batch-update traces.
- Replay-safe recorded steps, manual phase controls, responsive playback, dark/light theme and presentation mode.
- True probability heatmap, logic gate/synthetic/custom datasets, editable dataset table.
- Loss, accuracy, gradient norms, parameter histories, confusion matrix, precision, recall and F1.
- Numerical gradient checks and standalone NumPy implementation.

## Technology

React 18 · TypeScript · Vite · Tailwind CSS · Zustand · React Router (hash routing) · KaTeX · native Canvas · Chart.js · Vitest

## Architecture

```mermaid
flowchart LR
  Dataset --> Forward[Forward pass]
  Forward --> Loss
  Loss --> Backward[Manual chain rule]
  Backward --> Batch[Average batch gradients]
  Batch --> Update[Parameter update]
  Forward --> Trace[Independent snapshots]
  Backward --> Trace
  Batch --> Trace
  Trace --> Visualization[Canvas / KaTeX / Inspector]
  Update --> Metrics[Training metrics / heatmap]
```

Default network: **2 → 4 → 1**, tanh hidden activation, sigmoid output. Each dense matrix uses Float32Array storage. A forward pass computes weighted products, biases, pre-activations, activations and derivatives explicitly.

## Mathematics

Forward: z = Wa + b; a = f(z).

BCE: L = log(1 + exp(z)) − yz (computed stably). MSE: L = (a − y)².

For sigmoid + BCE, output error signal δ = a − y. For sigmoid + MSE, δ = 2(a − y)σ'(z).

Hidden error: δˡ = ((Wˡ⁺¹)ᵀδˡ⁺¹) ⊙ f'(zˡ). Weight gradient = δˡ(aˡ⁻¹)ᵀ; bias gradient = δˡ. Average gradients across the actual batch before subtracting η times each gradient. No parameter changes occur until all batch gradients have been calculated.

## Gradient checking

Each weight and bias is checked using central finite differences, nominal epsilon 0.001, with denominator based on the actual representable Float32 perturbation. Loss and intermediate sums use JavaScript Number (Float64). Absolute error tolerance: 0.0003 + 0.003 × |numerical derivative|. Tests cover all four hidden activations, both losses, multiple hidden layers and averaged batch gradients.

## Reproducible XOR experiment

| Parameter | Value |
|---|---|
| Architecture | 2–4–1 |
| Hidden activation | tanh |
| Output activation | sigmoid |
| Seed | 42 |
| Initialization | auto (Xavier) |
| Loss | binary cross-entropy |
| Batch size | 4 |
| Learning rate | 0.8 |
| Maximum epochs | 2000 |

Automated tests verify 100% **training accuracy** and final loss less than 20% of initial loss. Other configurations are not guaranteed to converge.

## Run locally

Node.js 22+ recommended.

```bash
npm ci
npm run dev
npm test
npm run build
npm run preview
```

Open the Vite URL with the configured base path `/backpropagation-playground/`.

## Deployment

The repository includes a GitHub Actions workflow that runs tests, builds the app and publishes the static output to GitHub Pages. In repository Settings → Pages, set the publishing source to GitHub Actions, then run the workflow. The demo is available after successful deployment:

https://pixel-nandani.github.io/backpropagation-playground/

## Python reference

```bash
pip install numpy
python public/implementations/backpropagation.py
```

This separate sigmoid network provides an executable reference and actual training loss, predicted probabilities and accuracy. In the verified run (seed 42, 5000 epochs, learning rate 1.0), its loss fell from 0.6952886 to 0.0013734, and predicted classes were [0,1,1,0] with 100% training accuracy.

## Screenshot checklist

The actual UI should be captured after deploying: full network, forward and backward trace, nonlinear boundary after training, and mobile layout. Browser screenshots were not produced in the local build environment; no fabricated screenshots are supplied.

## Educational use

Demonstrate forward multiplication, chain-rule differentiation, gradient averaging, and parameter updates. Compare different configurations and inspect numerical intermediate values. Training accuracy is not held-out test accuracy.

## License

MIT — see LICENSE.
