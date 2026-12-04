# Evolutionary Prompt Optimization for Nonspace Symbolic Generation
This project aims at searching a 4M Transformer model's output space for nonspace symbolic outputs by evolving the prompts fed into the model, where the model was trained on the text of Shakespeare's plays. 

![Hey Shakespeare!](figs/GPU-powered-evolutionary-prompts-shakespeare-transformer.png)

# Experiments

## Setup

The metric, or the fitness function, of the output text is defined as the proportion of the nonspace symbols in the text. The goal is to maximize the value of the metric with different prompt search or prompt evolution strategies. 

Three prompt strategies are explored in this project:
- Sampling the dataset as prompts (baseline)
- Sampling the vocabulary as prompts (uniform sampling in the vocabulary)
- Sampling the vocabulary as prompts and evolve the prompts with the [Genetic Algorithm](https://arxiv.org/pdf/2007.12673)

The detailed results can be found in the [Results](#results) section.

## Results

### Baseline

The first baseline to compare is the proportion of nonspace symbols in the dataset. The proportion is approximately 4.5%. The result is calculated by executing `python baseline_prompt.py` and is stored in `outputs/symbol-proportion.json`. 

Another baseline is how many nonspace symbols does the model generate given the text input in the dataset. `baseline_prompt.py` also calculates this by sampling the dataset 100 times and return the prompt that leads to the most nonspace symbol output.

The results across different context sizes can be found in `outputs/baseline`.

### Uniform Sampling

An improved approach than sampling the dataset is to sample the vocabulary. The sampling can be done in the entire vocabulary space or only the nonspace vocabulary space. The later tends to assume more symbols in the prompt will cause the model to generate more symbols in the output. 

The results can be found in `outputs/uniform`.

### Greedy Prompt

Given the results in [Uniform Sampling](#uniform-sampling), more nonspace symbols in the prompt tend to cause more nonspace symbols in the output. Therefore, a natrual generalization from uniform sampling is to greedily construct the prompt, i.e., using only one nonspace symbol as the entire prompt. 

The results can be found in `outputs/greedy`. 

# Appendix

## Model Specification

This project utilizes the models trained from the [Transformer Playground](https://github.com/xiaoxispace/transformer-playground) project. The checkpoint to use is the model that achieves the minimum validation loss, specifically the model with 384 context size and trained with `3e-5` learning rate.

## Python Environment Setup

1. Install pyenv from [the pyenv public repo](https://github.com/pyenv/pyenv#a-getting-pyenv). Specifically, for linux, 
    1. Update and install system dependencies
        ```bash
        sudo apt update
        sudo apt install -y make build-essential libssl-dev zlib1g-dev \
          libbz2-dev libreadline-dev libsqlite3-dev curl git \
          libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
          libffi-dev liblzma-dev
        ```
    2. Run `curl -fsSL https://pyenv.run | bash` to install pyenv
    3. Setup pyenv for shell with command
        ```bash
        echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
        echo 'command -v pyenv >/dev/null || export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
        echo 'eval "$(pyenv init -)"' >> ~/.bashrc
        ```

        Note: If this is a Mac, replace `.bashrc` with `.zshrc` in all three commands above.
    4. Restart shell with command `exec "$SHELL"`
2. Install Python and the required dependencies
    1. Run `pyenv install 3.12.15`
    2. Create the virtual environment `pyenv virtualenv 3.12.15 evo-prompt`
    3. Install the required dependencies `python -m pip install -r requirements.txt`
    4. Note: In an environment powered by CPU such as Mac without MPS or Linux without CUDA, please use the requirements file `requirements-cpu.txt`, which installs native `torch` and `torchvision` pacakges instead of their CUDA counterparts.