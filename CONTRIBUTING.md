# Contributing to Mistral Evals

Thank you for your interest in contributing to Mistral Evals! This document provides guidelines and instructions for contributing.

## Prerequisites

- **Python 3.10+**
- **NVIDIA GPU + CUDA** (required for running evaluations with vLLM; optional for running metric tests)

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/<your-username>/mistral-evals.git
   cd mistral-evals
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   pip install ruff pytest
   ```

## Code Style

This project uses [ruff](https://docs.astral.sh/ruff/) for linting and formatting, consistent with other Mistral repositories.

```bash
# Check for linting issues
ruff check eval/

# Check formatting
ruff format --check eval/

# Auto-fix linting issues
ruff check --fix eval/

# Auto-format code
ruff format eval/
```

## Running Tests

Metric unit tests do **not** require a GPU and can be run locally:

```bash
pytest tests/ -v
```

## Running Evaluations

To run an evaluation, first host a model with vLLM, then use the evaluation runner:

```bash
# Host a model
vllm serve mistralai/Pixtral-12B-2409 --config_format mistral --tokenizer_mode "mistral"

# Run an evaluation
python -m eval.run eval_vllm \
    --model_name mistralai/Pixtral-12B-2409 \
    --url http://0.0.0.0:8000 \
    --output_dir ~/tmp \
    --eval_name "mm_mt_bench"
```

Supported evaluations: `mm_mt_bench`, `vqav2`, `docvqa`, `mathvista`, `mmmu`, `chartqa`.

> **Note**: MM-MT-Bench requires the `OPENAI_API_KEY` environment variable for GPT-4o judge calls.

## Adding New Benchmarks

New benchmarks follow the `HuggingFaceEval` pattern:

1. **Create a new file** in `eval/tasks/` (e.g., `eval/tasks/my_benchmark.py`).
2. **Define a class** that inherits from `HuggingFaceEval` and implements the required methods for dataset loading, prompt formatting, and metric computation.
3. **Register the task** in `eval/tasks/__init__.py` by importing the class and adding it to `TASK_REGISTRY`:
   ```python
   from eval.tasks.my_benchmark import MyBenchmark

   TASK_REGISTRY = {
       # ... existing tasks ...
       "my_benchmark": MyBenchmark,
   }
   ```

Look at existing tasks like `eval/tasks/vqav2.py` or `eval/tasks/docvqa.py` for simple reference implementations.

## PR Workflow

1. **Fork** the repository and create a feature branch from `main`:
   ```bash
   git checkout -b feat/my-feature
   ```

2. **Use conventional commit messages**:
   - `fix:` for bug fixes
   - `feat:` for new features
   - `test:` for adding or updating tests
   - `ci:` for CI/CD changes
   - `docs:` for documentation updates

3. **Submit a pull request** targeting the `main` branch.

## Types of Contributions Welcome

- **Bug fixes**: Fixing issues in existing evaluation tasks or metrics
- **New benchmarks**: Adding support for additional evaluation datasets
- **New metrics**: Implementing additional scoring or evaluation metrics
- **Tests**: Expanding test coverage for metrics and utilities
- **Documentation**: Improving READMEs, docstrings, or guides
- **CI/CD**: Enhancing the continuous integration pipeline
