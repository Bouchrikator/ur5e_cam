#!/bin/bash
# Script to run IBVS experiments with different lambda values
# and generate comparison plots

# Configuration
WORKSPACE="/home/boucherikator/ur5e_cam"
LAMBDA_VALUES=(0.25 0.50 0.75)
EXPERIMENT_DURATION=30  # seconds per experiment

echo "=============================================="
echo "IBVS Lyapunov Comparison Experiment"
echo "=============================================="
echo "Lambda values: ${LAMBDA_VALUES[@]}"
echo "Duration per experiment: ${EXPERIMENT_DURATION}s"
echo "=============================================="

# Source workspace
source ${WORKSPACE}/devel/setup.bash

# Function to run a single experiment
run_experiment() {
    local lambda=$1
    local output_file="${WORKSPACE}/lyapunov_lambda_${lambda//./_}.csv"
    
    echo ""
    echo ">>> Running experiment with λ=${lambda}"
    echo ">>> Output: ${output_file}"
    
    # Start IBVS node in background
    timeout ${EXPERIMENT_DURATION} roslaunch ur5e_ibvs ur5e_ibvs_demo.launch \
        lambda:=${lambda} \
        lyapunov_file:=${output_file} &
    
    local pid=$!
    
    # Wait for experiment to complete
    sleep ${EXPERIMENT_DURATION}
    
    # Kill the node if still running
    kill $pid 2>/dev/null
    wait $pid 2>/dev/null
    
    echo ">>> Experiment λ=${lambda} complete"
    
    # Check if data was collected
    if [ -f "${output_file}" ]; then
        local lines=$(wc -l < "${output_file}")
        echo ">>> Data points collected: ${lines}"
    else
        echo ">>> WARNING: No data file created!"
    fi
}

# Run experiments
for lambda in "${LAMBDA_VALUES[@]}"; do
    run_experiment ${lambda}
    sleep 2  # Short pause between experiments
done

echo ""
echo "=============================================="
echo "All experiments complete!"
echo "=============================================="

# Generate comparison plot
echo ""
echo "Generating comparison plot..."
python3 ${WORKSPACE}/scripts/plot_lyapunov_smooth.py \
    ${WORKSPACE}/lyapunov_lambda_0_75.csv \
    ${WORKSPACE}/lyapunov_lambda_0_50.csv \
    ${WORKSPACE}/lyapunov_lambda_0_25.csv

echo ""
echo "Done! Check ${WORKSPACE}/lyapunov_comparison.png"
