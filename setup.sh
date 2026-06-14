#!/bin/bash
set -e

echo "Installing system dependencies..."
# Update apt-get and install ffmpeg for audio processing
sudo apt-get update && sudo apt-get install -y ffmpeg

echo "Installing Python dependencies with uv..."
# Install uv if not present
if ! command -v uv &> /dev/null; then
    pip install uv
fi

# Use uv to install from pyproject.toml
uv pip install --system -e ".[audio,ml,dev]"

echo "Downloading specific spaCy model (v3.8.0)..."
# Explicitly pin and download the en_core_web_lg model
uv pip install --system https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl

echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('vader_lexicon')"

echo "Setup complete."
