# Installation Guide for HiRE-3D

> **Note:** This document is prepared for the ACM MM double-blind review process. 

We highly recommend using [Anaconda](https://www.anaconda.com/) to manage your Python environment. Our codebase and the Mixture-of-Experts (MoE) routing modules have been extensively tested under the following system environment:

* **OS:** Ubuntu 20.04 / 22.04
* **GPU:** NVIDIA GPUs (e.g., A100 / V100)
* **CUDA:** 11.8
* **Python:** 3.10.x
* **PyTorch:** 2.2.0+cu118
* **PyTorch3D:** 0.7.7

### Step-by-step Installation

**1. Create and activate a conda environment:**
~~~shell
conda create -n hire3d python=3.10 -y
conda activate hire3d
~~~

**2. Install PyTorch:**
~~~shell
conda install pytorch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 pytorch-cuda=11.8 -c pytorch -c nvidia
~~~

**3. Automatically install all dependencies (including PyTorch3D and PyG backend):**
~~~shell
python install.py all 
~~~

> **Note:** The automatic installation script runs each step as a subprocess, matching the exact wheel versions for PyTorch3D and PyTorch Geometric (PyG) based on your local CUDA environment. The messages are only printed when a subprocess finishes. Therefore, it is normal for the terminal to seemingly hang when installing heavier packages like PyTorch3D or `torch_sparse`.

### Troubleshooting
From our experience, setting up 3D perception and graph-based environments can sometimes encounter CUDA version conflicts. If you experience any issues compiling the CUDA extensions, please double-check that your `nvcc --version` matches the PyTorch CUDA version (11.8). 

