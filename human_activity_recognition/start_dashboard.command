#!/bin/bash
# Shortcut to start the NeuroWatch Dashboard

# Get the directory of this script and cd into it
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "========================================================"
echo "  Starting NeuroWatch Dashboard..."
echo "========================================================"

# Activate the virtual environment
source venv/bin/activate

# Run the server
python verify_app.py
