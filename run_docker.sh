#!/bin/bash
# Script to run the UR5e IBVS Docker container

# Allow X server connections (for GUI)
xhost +local:docker

# Check for NVIDIA GPU
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected, using GPU-enabled container..."
    docker-compose up -d ur5e_ibvs
    docker exec -it ur5e_ibvs_container bash
else
    echo "No NVIDIA GPU detected, using CPU-only container..."
    docker-compose up -d ur5e_ibvs_nogpu
    docker exec -it ur5e_ibvs_container_nogpu bash
fi
