# mldl_htwg

Code accompanying the Machine and Deep Learning Lectures. Last updated: Winter Semester 2026/2027.

# Setup for Deep Learning

This repository uses:

-   the **Data Science Stack** (NumPy, Pandas, Matplotlib, etc.)
-   **Keras 3** with **PyTorch** and/or **JAX** as backend
-   **uv** as the package/environment manager (a much faster, modern
    alternative to plain `pip`) 🚀🚀🚀

------------------------------------------------------------------------

## 0. Quick start (optional): the course environment `htwg_dl_26`

You do **not** have to use this environment. If you already have a working
Python setup, or if you work in Google Colab, you can keep it. But if you
want an environment in which all notebooks of the deep learning part were
tested, you can create it from the file [requirements.txt](requirements.txt).

First install `uv` (see <https://docs.astral.sh/uv/getting-started/installation/>).
Then, in the root folder of this repository:

``` bash
uv venv htwg_dl_26 --python 3.12
source htwg_dl_26/bin/activate          # Windows: htwg_dl_26\Scripts\activate
uv pip install -r requirements.txt
```

To use the environment in Jupyter or VS Code, register it as a kernel:

``` bash
python -m ipykernel install --user --name htwg_dl_26 --display-name htwg_dl_26
```

Then select the kernel `htwg_dl_26` in your notebook. To check your setup,
run [dl_env_tester.ipynb](dl_env_tester.ipynb).

The sections below show how to build a similar environment step by step.

------------------------------------------------------------------------

## 1. Basic Data Science Stack (generic, all platforms)

### 1.1 Create a virtual environment

We call it `htwg_dl_26` and use `uv` to create it right inside the repository:

``` bash
uv venv htwg_dl_26 --python 3.12
```

### 1.2 Activate it

``` bash
source htwg_dl_26/bin/activate
```

### 1.3 Install scientific + Jupyter stack

``` bash
uv pip install numpy scipy pandas matplotlib seaborn tqdm scikit-learn jupyterlab ipykernel
```

------------------------------------------------------------------------

## 2. Deep Learning Stack (generic)

### 2.1 Install Keras 3

``` bash
uv pip install "keras>=3.0"
```

Keras 3 is backend-agnostic and can run on top of **PyTorch** or
**JAX** or TensorFlow (not recommended anymore).
You select the backend in your code **before** importing Keras via:

``` python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch"
import keras
```

------------------------------------------------------------------------

## 3. Platform-specific instructions

#### PyTorch (CPU-only, generic)

``` bash
uv pip install torch torchvision torchaudio
```

For CUDA-enabled Linux machines, follow the official instructions on the
PyTorch website.

#### JAX (CPU-only, generic)

``` bash
uv pip install jax
```

This works on all platforms, also on Apple Silicon (JAX then runs on the CPU,
which is fast enough for our notebooks). Do not install `jax-metal`.
For small networks, Keras with the JAX backend is much faster than with
the PyTorch backend.

For CUDA-enabled JAX on Linux, follow the official JAX installation
guide.

---------------------------------------------------------------------
## About **uv**

It's worth considering **uv** as our environment and package manager because it is fast, lightweight, and fully compatible with standard Python workflows. It uses a global package cache, so packages are downloaded and built only once, and subsequent environments simply link to them. This saves both installation time and disk space.


Conceptually, you can think of uv as:

- **a drop-in replacement for pip** (you just prefix commands with `uv`)
- **faster** (Rust-based, with global caching)
- **more reliable** (modern dependency resolver)
- using **standard Python venvs** instead of a separate ecosystem like conda

Example:

- `pip install numpy` → `uv pip install numpy`
- `python -m venv env` → `uv venv env` #create a virtual environment

Everything else works the same — just faster and cleaner.