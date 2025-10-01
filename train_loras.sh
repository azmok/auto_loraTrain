#!/bin/bash

# Parse config_ini.toml to extract step and network_rank range
parse_config() {
    local config_file="config_ini.toml"
    
    if [ ! -f "$config_file" ]; then
        echo "Error: config_ini.toml not found!"
        exit 1
    fi
    
    # Extract step value (handle both with/without quotes)
    STEP=$(grep "step" "$config_file" | grep -oP '=\s*\K[0-9]+' | head -1)
    
    # Extract network_rank range (handle format like [8-32] or "8-32")
    RANK_RANGE=$(grep "network_rank" "$config_file" | grep -oP '\[\s*\K[0-9]+-[0-9]+' | sed 's/\]//')
    
    # If the above didn't work, try alternative format
    if [ -z "$RANK_RANGE" ]; then
        RANK_RANGE=$(grep "network_rank" "$config_file" | grep -oP '=\s*"\K[0-9]+-[0-9]+')
    fi
    
    # Parse start and end values from range
    RANK_START=$(echo "$RANK_RANGE" | cut -d'-' -f1)
    RANK_END=$(echo "$RANK_RANGE" | cut -d'-' -f2)
    
    # Validate that we got values
    if [ -z "$STEP" ] || [ -z "$RANK_START" ] || [ -z "$RANK_END" ]; then
        echo "Error: Failed to parse config_ini.toml"
        echo "  Step: '$STEP'"
        echo "  Rank Start: '$RANK_START'"
        echo "  Rank End: '$RANK_END'"
        echo ""
        echo "Please check your config_ini.toml format. Expected:"
        echo "  step = 4"
        echo "  network_rank = [8-32]"
        exit 1
    fi
    
    echo "Configuration loaded:"
    echo "  Step: $STEP"
    echo "  Network Rank Range: $RANK_START to $RANK_END"
}

# Generate network rank values based on step
generate_ranks() {
    RANKS=()
    for ((rank=$RANK_START; rank<=$RANK_END; rank+=$STEP)); do
        RANKS+=($rank)
    done
    echo "  Generated Ranks: ${RANKS[@]}"
}

# Create temporary config file with updated network_dim and network_alpha
create_temp_config() {
    local dim=$1
    local alpha=$1  # alpha equals dim
    local temp_config="config_temp_rank_${dim}.toml"
    
    # Copy original config
    cp config.toml "$temp_config"
    
    # Update or add network_dim and network_alpha (overwrite if exists)
    if grep -q "^network_dim" "$temp_config"; then
        sed -i "s/^network_dim.*/network_dim = $dim/" "$temp_config"
    elif grep -q "^[[:space:]]*network_dim" "$temp_config"; then
        # Handle indented network_dim (inside sections)
        sed -i "s/^[[:space:]]*network_dim.*/network_dim = $dim/" "$temp_config"
    else
        echo "network_dim = $dim" >> "$temp_config"
    fi
    
    if grep -q "^network_alpha" "$temp_config"; then
        sed -i "s/^network_alpha.*/network_alpha = $alpha/" "$temp_config"
    elif grep -q "^[[:space:]]*network_alpha" "$temp_config"; then
        # Handle indented network_alpha (inside sections)
        sed -i "s/^[[:space:]]*network_alpha.*/network_alpha = $alpha/" "$temp_config"
    else
        echo "network_alpha = $alpha" >> "$temp_config"
    fi
    
    # Update output_dir if it exists (overwrite)
    if grep -q "^output_dir" "$temp_config"; then
        sed -i "s|^output_dir.*|output_dir = \"output/lora_dim_${dim}\"|" "$temp_config"
    elif grep -q "^[[:space:]]*output_dir" "$temp_config"; then
        sed -i "s|^[[:space:]]*output_dir.*|output_dir = \"output/lora_dim_${dim}\"|" "$temp_config"
    fi
    
    # Update output_name if it exists (overwrite)
    if grep -q "^output_name" "$temp_config"; then
        sed -i "s|^output_name.*|output_name = \"lora_rank_${dim}\"|" "$temp_config"
    elif grep -q "^[[:space:]]*output_name" "$temp_config"; then
        sed -i "s|^[[:space:]]*output_name.*|output_name = \"lora_rank_${dim}\"|" "$temp_config"
    fi
    
    echo "$temp_config"
}

# Train LoRA with specified network rank
train_lora() {
    local dim=$1
    local alpha=$1  # alpha equals dim
    
    echo ""
    echo "=========================================="
    echo "Training LoRA with network_dim=$dim, network_alpha=$alpha"
    echo "=========================================="
    
    # Create output directory for this rank
    local output_dir="output/lora_dim_${dim}"
    mkdir -p "$output_dir"
    
    # Create temporary config with updated dim and alpha
    local temp_config=$(create_temp_config $dim)
    
    echo "Using temporary config: $temp_config"
    
    # Run training command
    cd sd-scripts
    accelerate launch --num_cpu_threads_per_process=2 \
        train_network.py \
        --config_file="../$temp_config"
    
    local exit_code=$?
    cd ..
    
    # Save the config file to output directory for reference
    cp "$temp_config" "$output_dir/config_used.toml"
    echo "Config saved to: $output_dir/config_used.toml"
    
    # Clean up temporary config from root directory
    rm -f "$temp_config"
    
    if [ $exit_code -eq 0 ]; then
        echo "✓ Successfully trained LoRA with rank $dim"
    else
        echo "✗ Failed to train LoRA with rank $dim"
        return 1
    fi
}

# Main execution
main() {
    echo "Starting LoRA Training Pipeline"
    echo "==============================="
    
    # Check if config.toml exists
    if [ ! -f "config.toml" ]; then
        echo "Error: config.toml not found!"
        exit 1
    fi
    
    # Check if sd-scripts directory exists
    if [ ! -d "sd-scripts" ]; then
        echo "Error: sd-scripts directory not found!"
        exit 1
    fi
    
    # Check if train_network.py exists
    if [ ! -f "sd-scripts/train_network.py" ]; then
        echo "Error: sd-scripts/train_network.py not found!"
        exit 1
    fi
    
    # Parse configuration
    parse_config
    
    # Generate rank values
    generate_ranks
    
    # Train LoRA for each rank
    for rank in "${RANKS[@]}"; do
        train_lora $rank
    done
    
    echo ""
    echo "==============================="
    echo "All training completed!"
    echo "Results saved in: output/"
}

# Run main function
main