# AlignNormXL: Adaptive Normalization and Alignment-Based Optimizer
**FM216 – Monsoon 2025**  
**Plaksha University**

Authors:  
- Ananya R.  
- Gaganpreet  
- Jahnavi S.  
- Vibhav S.

---

## 📌 Project Overview
AlignNormXL is an experimental optimization algorithm that combines:

- Gradient normalization  
- Gradient–moment alignment  
- Adam-style variance adaptation  
- Per-parameter scaling  
- Step-norm clipping  
- Lookahead-style smoothing  

The goal is to improve stability on sharp or rapidly changing curvature landscapes while maintaining competitive performance on ML tasks.

This repository contains **all experiments, benchmarks, and implementations** used for the course project submission.

---

## 📂 Repository Contents

### 1. **NumPy Implementation**
`AlignNormXL-Code.py`

This file contains a clean, standalone **NumPy-based implementation** of AlignNormXL used for theoretical optimization experiments:

- Well-conditioned quadratic function  
- Ill-conditioned quadratic function  
- Rosenbrock function  

This version gives full control over parameters and gradients and matches the mathematical formulation from the paper/report.

---

### 2. **PyTorch Implementation**
`AlignNormXL-PyTorch.py`

This is the **PyTorch version** of AlignNormXL, designed for deep learning applications.  
Features include:

- Full integration with `torch.optim.Optimizer`  
- Works with autograd  
- Supports parameter groups and GPU training  
- Used for MNIST MLP experiments  

---

### 3. **Benchmark Notebook**
`AlignNormXL-BenchmarkResults.ipynb`

This Jupyter notebook contains:

- Full reproducible benchmarking pipeline  
- Quadratic optimization tests  
- Rosenbrock test  
- MNIST training experiments  
- Convergence plots and tables  
- Final accuracy comparisons for all optimizers  

---

### 4. **Project Report**
`AlignNormXLReport.pdf`

A full technical report containing:

- Mathematical derivation of the optimizer  
- Pseudocode  
- Benchmark results  
- Discussion of strengths/weaknesses  
- Limitations and future work  

---

## 🧪 Experiments Included
- **Quadratic (well-conditioned)**  
- **Quadratic (ill-conditioned)**  
- **Rosenbrock function**  
- **MNIST classification using an MLP**

Across all experiments, AlignNormXL performs competitively, with strengths in stability under curvature variation.


