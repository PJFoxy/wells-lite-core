# Contributing to Wells Lite Core

Thank you for your interest in Wells Lite Core! This is an ambitious, experimental research project exploring physics-native alternatives to transformer architectures. We welcome contributions from researchers, engineers, and enthusiasts alike.

## Code of Conduct

- Be respectful and inclusive.
- Approach discussions with curiosity and good faith.
- Credit ideas and prior work appropriately.
- Remember this is early-stage research — expectations around stability and APIs are different from mature libraries.

## Ways to Contribute

We especially value contributions in these areas:

- **Research & Theory**: Improvements to the geometric formulation, new physical analogies, analysis of emergent behaviors.
- **Code**: Refactoring for clarity/performance, new features in `wells_core/`, better numerical stability in the integrator.
- **Documentation**: Improving the whitepaper, architecture docs, docstrings, examples.
- **Experiments & Evaluation**: Training runs, ablation studies, comparisons to baselines, physics diagnostics.
- **Tooling & Visualization**: Better demos, interactive notebooks, diagnostic dashboards, figures for the paper.
- **Bug Reports & Issues**: Clear reproduction steps and physics observations are gold.
- **Discussions**: High-signal ideas in the Discussions tab.

## Development Setup

```bash
# Clone
git clone https://github.com/PJFoxy/wells-lite-core.git
cd wells-lite-core

# Create environment (recommended)
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows

# Install
pip install -r requirements.txt
# For development
pip install ruff black pytest
```

Key entry points:

- `python -m demos.run_physics_demo` — interactive physics-aware chat
- `python -m demos.train_physics_toy --steps 10` — minimal Phase 2 training loop
- `python -m wells_core` or import `from wells_core import WellsLiteCore`

## Project Structure Highlights

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the module READMEs under `wells_core/*/README.md`.

## Pull Request Process

1. Fork the repo and create a feature branch from `main`.
2. Make your changes. Keep commits focused.
3. If your change affects behavior, add or update tests in `tests/`.
4. Run linting: `ruff check wells_core tests` and `black --check .`
5. Update relevant documentation (whitepaper sections, ARCHITECTURE.md, module READMEs).
6. Open a PR with a clear description:
   - What problem or idea it addresses
   - How it was tested
   - Any physics or geometric rationale
7. Be responsive to review feedback.

We may request changes. That's normal for research code.

## Commit Messages

Use clear, descriptive messages. For larger changes, reference relevant issues or discussions.

## License

By contributing, you agree that your contributions will be licensed under the same [Apache-2.0](LICENSE) license as the project.

## Questions?

Open a [Discussion](https://github.com/PJFoxy/wells-lite-core/discussions) or an Issue. We're happy to help you find a good first contribution.

Thank you for helping push the boundaries of what language models can be.
