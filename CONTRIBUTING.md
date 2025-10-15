# Contributing to Post-OCR Intelligence Benchmark

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version, GPU)

### Suggesting Enhancements

For feature requests:
- Describe the enhancement in detail
- Explain why it would be useful
- Provide examples if possible

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
   - Follow PEP 8 style guide
   - Add docstrings to functions
   - Update tests if applicable
4. **Commit your changes**
   ```bash
   git commit -m "Add feature: your feature description"
   ```
5. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```
6. **Create a Pull Request**

## Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/post_ocr_intelligence_benchmark.git
cd post_ocr_intelligence_benchmark

# Install in development mode
pip install -e .
pip install -r requirements.txt

# Run tests
pytest tests/
```

## Code Style

- Follow PEP 8
- Use type hints where appropriate
- Write docstrings for all public functions
- Keep functions focused and small

## Testing

- Add tests for new features
- Ensure all tests pass before submitting PR
- Aim for >80% code coverage

## Documentation

- Update README.md if adding new features
- Add docstrings to new functions
- Update module READMEs as needed

## Questions?

Feel free to open an issue for any questions!

