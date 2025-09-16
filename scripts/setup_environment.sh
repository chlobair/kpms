#!/bin/bash
# Setup script for KPMS environment

set -e  # Exit on any error

echo "Setting up KPMS environment..."

# Check if we're on Sherlock
if [[ "$HOSTNAME" == *"sherlock"* ]]; then
    echo "Detected Sherlock cluster environment"
    
    # Load required modules
    module load python/3.9.0
    module load cuda/11.8  # Only if using GPU
    
    # Create conda environment
    conda create -n kpms_env python=3.9 -y
    source activate kpms_env
    
    echo "Sherlock environment setup complete"
else
    echo "Setting up local environment"
    
    # Create virtual environment
    python -m venv venv
    source venv/bin/activate
    
    echo "Local environment setup complete"
fi

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "Creating project directories..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/external
mkdir -p outputs
mkdir -p models
mkdir -p logs

# Set up Oak mount point (if on local machine)
if [[ "$HOSTNAME" != *"sherlock"* ]]; then
    echo "Setting up Oak mount point..."
    echo "Please ensure your Oak server is mounted at /Volumes/oak"
    echo "If not, mount it using:"
    echo "sshfs your_username@your_oak_server.stanford.edu:/path/to/your/data /Volumes/oak"
fi

echo "Environment setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit config/local_config.yaml or config/sherlock_config.yaml with your settings"
echo "2. Update the Sherlock job template with your account information"
echo "3. Test the installation with: python -m src.main --help"
