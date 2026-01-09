#!/usr/bin/env python3
"""
PDF Report Generator

Automatically generates a comprehensive PDF report from analysis results.
Scans the output folder structure and creates LaTeX document with all plots.

Usage:
    python scripts/create_report.py --config case-1 --output report.pdf
    # or full path
    python scripts/create_report.py --config configs/case-1/analysis_config.json --output report.pdf
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import subprocess
import shutil


REPO_ROOT = Path(__file__).resolve().parents[1]

# Core imports
from metatextile_mechanalyzer.core.json_utils import load_json
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder


def get_base_output_folder(config_path: Path) -> Path:
    """
    Get the base output folder from config, using the same logic as get_analysis_output_folder.
    If the exact folder doesn't exist, look for folders with similar names.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or folder containing it
        
    Returns
    -------
    base_output : Path
        Base output folder path
    """
    # Ensure config_path points to the JSON file
    if config_path.is_dir():
        config_path = config_path / 'analysis_config.json'
    
    # Load config
    config = load_json(config_path)
    
    # Get base paths from config
    data_folder = Path(config['data_folder'])
    output_folder_name = config.get('output_folder', 'results_analysis_2')
    
    # Make data_folder absolute if relative (relative to project root = cwd)
    if not data_folder.is_absolute():
        data_folder = Path.cwd() / data_folder
    
    # Output goes in parent of data_folder: {data_folder}/../{output_folder}
    expected_base_output = data_folder.parent / output_folder_name
    
    # Check if the expected folder exists
    if expected_base_output.exists():
        return expected_base_output
    
    # If not, look for folders that start with the output_folder_name
    parent_dir = data_folder.parent
    for item in parent_dir.iterdir():
        if item.is_dir() and item.name.startswith(output_folder_name):
            return item
    
    # If still not found, return the expected path (it might be created later)
    return expected_base_output


def discover_analysis_structure(output_folder: Path) -> Dict[str, Dict[str, List[Path]]]:
    """
    Automatically discover analysis structure from folder hierarchy.

    Returns:
        {
            'stiffness': {
                'ashby': [path/to/trajectory_*.png, ...],
                'load_bearing': [path/to/cycle_only/*.png, ...],
                ...
            },
            'energy_and_recovery': {...},
            ...
        }
    """
    structure = {}

    # Find all analysis type directories (stiffness, energy_and_recovery, friction, etc.)
    for analysis_type_dir in output_folder.iterdir():
        if not analysis_type_dir.is_dir():
            continue

        analysis_type = analysis_type_dir.name
        structure[analysis_type] = {}

        # Find all sub-analysis directories within each analysis type
        for sub_analysis_dir in analysis_type_dir.iterdir():
            if not sub_analysis_dir.is_dir():
                continue

            sub_analysis = sub_analysis_dir.name
            plots_dir = sub_analysis_dir / 'plots'

            if not plots_dir.exists():
                continue

            # Collect images based on rules
            images = collect_images_from_plots_dir(plots_dir, analysis_type, sub_analysis)
            if images:  # Only add if there are images
                structure[analysis_type][sub_analysis] = images

    return structure


def collect_images_from_plots_dir(plots_dir: Path, analysis_type: str, sub_analysis: str) -> List[Path]:
    """
    Collect images from plots directory following specific rules.

    Always include images directly in plots/.
    Special handling for load_bearing: also include cycle_only subfolder.
    """
    images = []

    # Always include images directly in plots/
    images.extend(plots_dir.glob('*.png'))
    images.extend(plots_dir.glob('*.jpg'))
    images.extend(plots_dir.glob('*.jpeg'))

    # Special case for load_bearing: also include cycle_only subfolder
    if sub_analysis == 'load_bearing':
        cycle_only_dir = plots_dir / 'cycle_only'
        if cycle_only_dir.exists():
            images.extend(cycle_only_dir.glob('*.png'))
            images.extend(cycle_only_dir.glob('*.jpg'))
            images.extend(cycle_only_dir.glob('*.jpeg'))

    # Sort images for consistent ordering
    images.sort()
    return images


def format_title(name: str) -> str:
    """Convert folder names to readable titles."""
    title_map = {
        'stiffness': 'Stiffness Analysis',
        'energy_and_recovery': 'Energy and Recovery Analysis',
        'friction': 'Friction Analysis',
        'ashby': 'Ashby Analysis',
        'modulus_variation': 'Modulus Variation Analysis',
        'initial_modulus': 'Initial Modulus Analysis',
        'load_bearing': 'Load Bearing Analysis',
        'absorption_analysis': 'Absorption Analysis',
        'multicycle_analysis': 'Multicycle Analysis',
        'friction_analysis': 'Friction Analysis'
    }

    # Try exact match first, then try to make it readable
    if name in title_map:
        return title_map[name]

    # Fallback: replace underscores with spaces and capitalize
    return name.replace('_', ' ').title()


def generate_caption(filename: str) -> str:
    """Generate a meaningful caption from filename."""
    # Remove file extension
    name = Path(filename).stem

    # Replace underscores with spaces and capitalize
    caption = name.replace('_', ' ').title()

    # Special cases
    caption = caption.replace('Vs', 'vs.')
    caption = caption.replace('Mpa', 'MPa')
    caption = caption.replace('E Tan', 'Tangent Modulus')
    caption = caption.replace('E Eff', 'Effective Modulus')
    caption = caption.replace('E Solid', 'Solid Modulus')

    return caption


def generate_latex_document(structure: Dict[str, Dict[str, List[Path]]],
                          config_name: str,
                          output_folder: Path) -> str:
    """Generate LaTeX document content."""

    latex_content = []

    # LaTeX header
    latex_content.append(r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{float}
\usepackage[margin=1in]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage{fancyhdr}
\usepackage{lastpage}

% Page style
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\leftmark}
\fancyhead[R]{\thepage\ of \pageref{LastPage}}

\begin{document}

% Title page
\begin{titlepage}
    \centering
    \vspace*{2cm}
    {\Huge\bfseries Analysis Report\par}
    \vspace{1cm}
    {\Large Configuration: """ + config_name + r"""\par}
    \vspace{0.5cm}
    {\Large Generated on: \today\par}
    \vspace{2cm}
    {\Large\itshape Textile Data Treatment System\par}
\end{titlepage}

% Table of contents
\tableofcontents
\newpage

""")

    # Generate sections and subsections
    for analysis_type, sub_analyses in structure.items():
        section_title = format_title(analysis_type)
        latex_content.append(f"\\section{{{section_title}}}\n")

        for sub_analysis, images in sub_analyses.items():
            subsection_title = format_title(sub_analysis)
            latex_content.append(f"\\subsection{{{subsection_title}}}\n")

            if not images:
                latex_content.append("No plots available for this analysis.\n\n")
                continue

            # Group images in pairs for side-by-side layout
            for i in range(0, len(images), 2):
                latex_content.append("\\begin{figure}[H]\n")
                latex_content.append("    \\centering\n")

                # First image
                if i < len(images):
                    img_path = images[i].relative_to(output_folder)
                    caption = generate_caption(images[i].name)
                    latex_content.append("    \\begin{minipage}{0.48\\textwidth}\n")
                    latex_content.append(f"        \\includegraphics[width=\\textwidth]{{{img_path}}}\n")
                    latex_content.append(f"        \\caption{{{caption}}}\n")
                    latex_content.append("    \\end{minipage}\n")

                # Second image (if exists)
                if i + 1 < len(images):
                    img_path = images[i + 1].relative_to(output_folder)
                    caption = generate_caption(images[i + 1].name)
                    latex_content.append("    \\hfill\n")
                    latex_content.append("    \\begin{minipage}{0.48\\textwidth}\n")
                    latex_content.append(f"        \\includegraphics[width=\\textwidth]{{{img_path}}}\n")
                    latex_content.append(f"        \\caption{{{caption}}}\n")
                    latex_content.append("    \\end{minipage}\n")

                latex_content.append("\\end{figure}\n\n")

                # Add page break every few figures to prevent overcrowding
                if (i // 2 + 1) % 3 == 0 and i + 2 < len(images):
                    latex_content.append("\\newpage\n\n")

    # LaTeX footer
    latex_content.append(r"""\end{document}""")

    return ''.join(latex_content)


def compile_latex_to_pdf(tex_file: Path, output_dir: Path) -> bool:
    """Compile LaTeX file to PDF using pdflatex."""
    try:
        # Change to output directory for compilation
        original_cwd = Path.cwd()
        import os
        os.chdir(output_dir)

        # Run pdflatex twice for proper references
        for i in range(2):
            result = subprocess.run(
                ['pdflatex', '-interaction=nonstopmode', tex_file.name],
                capture_output=True,
                text=True,
                timeout=60
            )
            if result.returncode != 0:
                if i == 0:  # Only warn on first run, second run might succeed
                    print(f"Warning: pdflatex run {i+1} failed: {result.stderr[:200]}...")
                else:
                    print(f"Note: pdflatex run {i+1} had issues but continuing")

        # Check if PDF was created (be lenient - sometimes warnings don't prevent PDF creation)
        pdf_file = tex_file.with_suffix('.pdf')
        success = pdf_file.exists()
        
        if success:
            print(f"✓ PDF generated successfully: {pdf_file}")
            
            # Clean up auxiliary files
            aux_extensions = ['.aux', '.log', '.out', '.fls', '.fdb_latexmk', '.synctex.gz', '.tex']
            for ext in aux_extensions:
                aux_file = tex_file.with_suffix(ext)
                if aux_file.exists():
                    aux_file.unlink()
                    print(f"  Cleaned up: {aux_file.name}")
            
            print(f"✓ Report saved as: {pdf_file}")
        else:
            print("✗ PDF generation failed - no PDF file created")

        return success

    except subprocess.TimeoutExpired:
        print("✗ PDF compilation timed out")
        return False
    except FileNotFoundError:
        print("✗ pdflatex not found. Please install LaTeX (TeX Live, MiKTeX, etc.)")
        return False
    except Exception as e:
        print(f"✗ PDF compilation failed: {e}")
        return False
    finally:
        # Restore original working directory
        os.chdir(original_cwd)


def main():
    parser = argparse.ArgumentParser(description='Generate PDF report from analysis results')
    parser.add_argument('--config', required=True, help='Path to config folder (e.g., case-1) or analysis_config.json')
    parser.add_argument('--output', default='analysis_report.pdf', help='Output PDF filename (saved in the results folder from config)')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')

    args = parser.parse_args()

    # Resolve config path
    config_path = Path(args.config)
    if not config_path.is_absolute() and not config_path.exists():
        configs_dir = REPO_ROOT / 'configs'

        if (configs_dir / config_path / 'analysis_config.json').exists():
            config_path = configs_dir / config_path
        elif (configs_dir / config_path).exists():
            config_path = configs_dir / config_path
        elif (Path.cwd() / config_path).exists():
            config_path = Path.cwd() / config_path

    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    if config_path.is_dir():
        config_file = config_path / 'analysis_config.json'
    else:
        config_file = config_path

    if not config_file.exists():
        print(f"Error: Config file not found: {config_file}")
        return 1

    # Load configuration and get output folder using proper utilities
    try:
        output_folder = get_base_output_folder(config_file)

        if not output_folder.exists():
            print(f"Error: Output folder not found: {output_folder}")
            return 1

    except Exception as e:
        print(f"Error loading config or determining output folder: {e}")
        return 1

    # Get config name for title
    config_name = config_path.name

    # Get config name for title
    config_name = config_path.name

    if args.verbose:
        print(f"Config: {config_name}")
        print(f"Output folder: {output_folder}")
        print("Discovering analysis structure...")

    # Discover analysis structure
    structure = discover_analysis_structure(output_folder)

    if not structure:
        print("No analysis results found in output folder")
        return 1

    if args.verbose:
        print("Found analysis structure:")
        for analysis_type, sub_analyses in structure.items():
            print(f"  {analysis_type}:")
            for sub_analysis, images in sub_analyses.items():
                print(f"    {sub_analysis}: {len(images)} images")

    # Generate LaTeX document
    latex_content = generate_latex_document(structure, config_name, output_folder)

    # Write LaTeX file
    tex_filename = Path(args.output).stem + '.tex'
    tex_file = output_folder / tex_filename

    try:
        with open(tex_file, 'w', encoding='utf-8') as f:
            f.write(latex_content)
        print(f"✓ LaTeX file written: {tex_file}")
    except Exception as e:
        print(f"Error writing LaTeX file: {e}")
        return 1

    # Compile to PDF (this will clean up auxiliary files and save PDF in output_folder)
    print("Compiling LaTeX to PDF...")
    success = compile_latex_to_pdf(tex_file, output_folder)

    if success:
        pdf_file = tex_file.with_suffix('.pdf')
        print(f"✓ Report saved as: {pdf_file}")
        return 0
    else:
        print("PDF compilation failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())