#!/usr/bin/env python3
"""
Generate XY plot grid from LoRA training samples.
Rows: different network dimensions
Columns: different epochs
"""

import os
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import argparse


def extract_epoch_number(filename):
    """Extract epoch number from filename like 'lora_rank_32_e000001_00_20251001160758.png'"""
    match = re.search(r'_e(\d+)_', filename)
    return int(match.group(1)) if match else None


def extract_dim_number(folder_name):
    """Extract dimension number from folder name like 'lora_dim_32'"""
    match = re.search(r'lora_dim_(\d+)', folder_name)
    return int(match.group(1)) if match else None


def collect_images(input_dir):
    """
    Collect all sample images organized by dimension and epoch.
    Returns: dict[dim][epoch] = image_path
    """
    output_path = Path(input_dir)
    images_by_dim = {}
    
    # Find all lora_dim_* directories
    for dim_dir in sorted(output_path.glob('lora_dim_*')):
        dim = extract_dim_number(dim_dir.name)
        if dim is None:
            continue
            
        sample_dir = dim_dir / 'sample'
        if not sample_dir.exists():
            print(f"Warning: No sample directory in {dim_dir.name}")
            continue
        
        images_by_dim[dim] = {}
        
        # Collect all images in sample directory
        for img_file in sorted(sample_dir.glob('*.png')):
            epoch = extract_epoch_number(img_file.name)
            if epoch is not None:
                images_by_dim[dim][epoch] = img_file
    
    return images_by_dim


def create_grid(images_by_dim, output_file='xy_plot.png', 
                label_font_size=40, margin=10, label_margin=80):
    """
    Create XY plot grid image.
    Rows: dimensions, Columns: epochs
    """
    if not images_by_dim:
        print("Error: No images found!")
        return
    
    # Get sorted dimensions and epochs
    dims = sorted(images_by_dim.keys())
    all_epochs = set()
    for dim_images in images_by_dim.values():
        all_epochs.update(dim_images.keys())
    epochs = sorted(all_epochs)
    
    print(f"Found {len(dims)} dimensions: {dims}")
    print(f"Found {len(epochs)} epochs: {epochs}")
    
    # Load first image to get dimensions
    first_dim = dims[0]
    first_epoch = epochs[0]
    if first_epoch not in images_by_dim[first_dim]:
        print("Error: Missing first image!")
        return
    
    sample_img = Image.open(images_by_dim[first_dim][first_epoch])
    img_width, img_height = sample_img.size
    
    print(f"Image size: {img_width}x{img_height}")
    
    # Calculate grid dimensions with proper margins
    grid_width = label_margin + len(epochs) * (img_width + margin) + margin
    grid_height = label_margin + len(dims) * (img_height + margin) + margin
    
    # Create blank canvas
    grid = Image.new('RGB', (grid_width, grid_height), color='white')
    draw = ImageDraw.Draw(grid)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", label_font_size)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", label_font_size)
        except:
            font = ImageFont.load_default()
    
    # Draw column labels (epochs) with more bottom margin
    epoch_label_margin = 20  # Add space below epoch labels
    for col_idx, epoch in enumerate(epochs):
        x = label_margin + col_idx * (img_width + margin) + img_width // 2
        y = (label_margin - epoch_label_margin) // 2
        text = f"E{epoch}"
        # Center the text
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        draw.text((x - text_width // 2, y), text, fill='black', font=font)
    
    # Draw row labels (dims) with more right margin
    dim_label_margin = 20  # Add space to the right of dim labels
    for row_idx, dim in enumerate(dims):
        # Draw dimension label
        y = label_margin + row_idx * (img_height + margin) + img_height // 2
        x = (label_margin - dim_label_margin) // 2
        text = f"D{dim}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_height = bbox[3] - bbox[1]
        text_width = bbox[2] - bbox[0]
        draw.text((x - text_width // 2, y - text_height // 2), text, fill='black', font=font)
        
        # Draw images for this dimension
        for col_idx, epoch in enumerate(epochs):
            if epoch in images_by_dim[dim]:
                img_path = images_by_dim[dim][epoch]
                img = Image.open(img_path)
                
                # Resize if necessary
                if img.size != (img_width, img_height):
                    img = img.resize((img_width, img_height), Image.Resampling.LANCZOS)
                
                # Calculate position
                x = label_margin + col_idx * (img_width + margin)
                y = label_margin + row_idx * (img_height + margin)
                
                # Paste image
                grid.paste(img, (x, y))
            else:
                # Draw placeholder for missing image
                x = label_margin + col_idx * (img_width + margin)
                y = label_margin + row_idx * (img_height + margin)
                draw.rectangle(
                    [x, y, x + img_width, y + img_height],
                    fill='lightgray',
                    outline='darkgray'
                )
                draw.text(
                    (x + img_width // 2 - 30, y + img_height // 2 - 10),
                    "Missing",
                    fill='darkgray',
                    font=font
                )
    
    # Save the grid
    grid.save(output_file, quality=95)
    print(f"Grid saved to: {output_file}")
    print(f"Grid size: {grid_width}x{grid_height}")


def main():
    parser = argparse.ArgumentParser(
        description='Create XY plot grid from LoRA training samples'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        default='output',
        help='Directory containing lora_dim_* folders (default: output)'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default='xy_plot.png',
        help='Output filename for the grid image (default: xy_plot.png)'
    )
    parser.add_argument(
        '--font_size',
        type=int,
        default=40,
        help='Font size for labels (default: 40)'
    )
    parser.add_argument(
        '--margin',
        type=int,
        default=10,
        help='Margin between images in pixels (default: 10)'
    )
    
    args = parser.parse_args()
    
    # Collect images
    print(f"Scanning directory: {args.input_dir}")
    images_by_dim = collect_images(args.input_dir)
    
    if not images_by_dim:
        print("No images found! Please check the output directory structure.")
        return
    
    # Create grid
    create_grid(
        images_by_dim,
        output_file=args.output_file,
        label_font_size=args.font_size,
        margin=args.margin
    )


if __name__ == '__main__':
    main()