#!/bin/bash

# Activate conda environment
conda activate venv

# Install requirements if not already installed
pip install -r requirements.txt

# Load dataset
python load_dataset.py --limit 100 --output evals/data/soap_notes.jsonl

# Run the dashboard
streamlit run dashboard.py --server.port 8501 --server.address 0.0.0.0