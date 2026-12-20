---
title: "Step 1: Set up a virtual Python environment"
sidebar:
  order: 1
---


Setting up MapReader takes three steps: set up a Python environment (this page),
[install MapReader](../2-install-mapreader/), and
[make the environment available in Jupyter](../3-add-virtual-environment-to-notebooks/).
Each step offers a few methods. Pick one per step; you can mix them, for example conda here and pip in step 2.

:::note
Run these commands from your terminal.
:::

The most recent version of MapReader supports Python versions 3.9-3.12.

## Method 1: Using conda (recommended)

We recommend installing MapReader using either Anaconda ([installation instructions here](https://docs.anaconda.com/anaconda/install/)) or miniconda ([installation instructions here](https://docs.conda.io/en/latest/miniconda.html)). A discussion of which of these to choose can be found [here](https://docs.conda.io/projects/conda/en/stable/user-guide/install/download.html).

Once you have installed either Ananconda or miniconda, open your terminal and use the following commands to set up your virtual Python environment:

- Create a new conda environment for `mapreader` (you can call this whatever you like, we use `mapreader`):

  ``` bash
  conda create -n mapreader python=3.12
  ```

  This will create a conda enviroment for you to install MapReader and its dependencies into.

- Activate your conda environment:

  ``` bash
  conda activate mapreader
  ```

## Method 2: Using venv or other

If you would like not to use conda, you are more than welcome to set up a virtual Python environment using other methods.

For example, if you would like to use venv, open your terminal and use the following commands to set up your virtual Python environment:

- First, importantly, check which version of Python your system is using:

  ``` bash
  python3 --version
  ```

  If this returns a version below 3.9, you will need download an updated Python version. You can do this by downloading from [here](https://www.python.org/downloads/) (make sure you download the right one for your operating system).

  You should then run the above command again to check your Python version has updated.

- Create a new virtual Python environment for `mapreader` (you can call this whatever you like, we use `mapreader`):

  ``` bash
  python3 -m venv mapreader
  ```

- Activate your virtual environment:

  ``` bash
  source mapreader/bin/activate
  ```
