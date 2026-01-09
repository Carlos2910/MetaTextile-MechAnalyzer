#!/usr/bin/env python3
"""
Simplified auto-generation of sample metadata and analysis configs from plotting config.

NO DEPENDENCY ON results.xlsx - all data extracted from sample naming and manual inputs.
"""

from pathlib import Path
import json
from typing import Dict, List, Set, Optional, Tuple
import warnings

from metatextile_mechanalyzer.core.sample_metadata import SampleMetadata, SampleDatabase, ArchitectureType, FabricationType
from metatextile_mechanalyzer.core.sample_name_parser import parse_sample_name, ParsedSampleName

from metatextile_mechanalyzer.plotting.plot_config import PlotConfig


def extract_sample_types_from_plot_config(plot_config: PlotConfig) -> Set[str]:
    """Extract all sample types from plot configuration.
    
    Args:
        plot_config: PlotConfig object
        
    Returns:
        Set of type names (e.g., {'W6_100', 'AW6-2x2_100', 'AL6-4x4'})
    """
    types = set()
    for group in plot_config.type_groups:
        types.update(group.types)
    return types


def get_material_for_type(sample_type: str, plot_config: PlotConfig) -> str:
    """Get the material for a sample type from plot configuration.
    
    Args:
        sample_type: Sample type string
        plot_config: PlotConfig object
        
    Returns:
        Material name (e.g., 'Nitinol', 'Steel'), defaults to 'Nitinol' if not found
    """
    for group in plot_config.type_groups:
        if sample_type in group.types:
            return group.material
    return 'Nitinol'  # Default


def get_representative_color_for_type(sample_type: str, plot_config: PlotConfig) -> str:
    """Get the representative color palette name for a sample type.
    
    Args:
        sample_type: Sample type string
        plot_config: PlotConfig object
        
    Returns:
        Palette name (e.g., 'gray', 'blue', 'pink')
    """
    return plot_config.representative_color_mapping.get(sample_type, 'gray')


def create_sample_metadata_from_naming(
    sample_type: str, 
    plot_config: PlotConfig
) -> SampleMetadata:
    """Create sample metadata using only information from sample naming and defaults.
    
    Args:
        sample_type: Sample type string (e.g., 'W6_100', 'AW6-2x2_100')
        plot_config: PlotConfig object with color mapping and material info
        
    Returns:
        SampleMetadata object with naming-derived and default properties
    """
    # Parse the sample name
    parsed = parse_sample_name(sample_type)
    
    # Get material from plot_config
    material = get_material_for_type(sample_type, plot_config)
    
    if parsed is None:
        warnings.warn(f"Could not parse sample name: {sample_type}")
        # Create minimal metadata
        return SampleMetadata(
            sample_id=sample_type,
            material_name=material,
            architecture_type=ArchitectureType.UNIT_CELL,
            fabrication_type=FabricationType.BRAIDED,
            height=None,  # Manual input required
            diameter=5.0,  # Default
            fiber_radius=0.2,  # Default
            notes=f"Unparsed sample type: {sample_type}"
        )
    
    # Extract architecture and fabrication type
    if parsed.arch_prefix == 'W':
        architecture = ArchitectureType.UNIT_CELL
        fabrication = FabricationType.BRAIDED
    elif parsed.arch_prefix == 'L':
        architecture = ArchitectureType.UNIT_CELL
        fabrication = FabricationType.LATTICE
    elif parsed.arch_prefix == 'AW':
        architecture = ArchitectureType.ARCHITECTED
        fabrication = FabricationType.BRAIDED
    elif parsed.arch_prefix == 'AL':
        architecture = ArchitectureType.ARCHITECTED
        fabrication = FabricationType.LATTICE
    else:
        architecture = ArchitectureType.UNIT_CELL
        fabrication = FabricationType.BRAIDED
    
    # Determine fiber gap (None for lattices)
    if fabrication == FabricationType.LATTICE:
        fiber_gap = None
    else:
        # fiber_gap comes from gap_values (already in mm from parser)
        fiber_gap = parsed.gap_values[0] if parsed.gap_values else None
    
    # Derive unit cell repetition info (PxU)
    rep_x = parsed.repetitions_x if parsed.repetitions_x is not None else 1
    rep_y = parsed.repetitions_y if parsed.repetitions_y is not None else 1
    total_cells = rep_x * rep_y if rep_x and rep_y else None

    # Create sample metadata
    return SampleMetadata(
        sample_id=sample_type,
        material_name=material,
        architecture_type=architecture,
        fabrication_type=fabrication,
        height=None,  # Manual input required
        diameter=5.0,  # Default for architected samples
        num_fibers=parsed.num_fibers,
        fiber_radius=0.2,  # Default Nitinol fiber radius
        fiber_gap=fiber_gap,
        braid_angle=None,  # Not extracted from naming
        unit_cells_x=rep_x,
        unit_cells_y=rep_y,
        total_unit_cells=total_cells,
        notes=f"Auto-generated from sample type: {sample_type}"
    )


def generate_sample_database_from_plot_config(
    plot_config: PlotConfig
) -> SampleDatabase:
    """Generate sample database with one entry per type from plot configuration.
    
    Only includes information derivable from sample naming and defaults.
    Height and other measured properties must be added manually.
    
    Args:
        plot_config: PlotConfig object
        
    Returns:
        SampleDatabase with one sample per type and representative color mapping
    """
    sample_types = extract_sample_types_from_plot_config(plot_config)
    
    sample_db = SampleDatabase()
    
    for sample_type in sorted(sample_types):
        sample_metadata = create_sample_metadata_from_naming(sample_type, plot_config)
        sample_db.add_sample(sample_metadata)
    
    # Store the representative color mapping from plot config
    sample_db.representative_color_mapping = dict(plot_config.representative_color_mapping)
    
    return sample_db


def detect_gibson_ashby_groups(sample_types: Set[str]) -> List[List[str]]:
    """Detect groups of samples that should be analyzed together for Gibson-Ashby.
    
    Groups samples with same architecture prefix and gap but different fiber numbers.
    E.g., ['W6_100', 'W9_100', 'W12_100'] would be one group.
    
    Args:
        sample_types: Set of sample type strings
        
    Returns:
        List of groups, each group is a list of type names
    """
    # Parse all samples
    parsed_samples: Dict[str, ParsedSampleName] = {}
    for sample_type in sample_types:
        parsed = parse_sample_name(sample_type)
        if parsed:
            parsed_samples[sample_type] = parsed
    
    # Group by (architecture_prefix, fiber_gap, modifier_string)
    groups_dict: Dict[Tuple[str, Optional[float], str], List[str]] = {}
    
    for sample_type, parsed in parsed_samples.items():
        # Create key for grouping
        key = (
            parsed.arch_prefix,
            parsed.gap_values[0] if parsed.gap_values else None,
            ""  # modifier_string not in new parser
        )
        
        if key not in groups_dict:
            groups_dict[key] = []
        groups_dict[key].append(sample_type)
    
    # Filter groups with at least 2 members (needed for Gibson-Ashby fitting)
    gibson_ashby_groups = [
        sorted(group, key=lambda x: parsed_samples[x].num_fibers)
        for group in groups_dict.values()
        if len(group) >= 2
    ]
    
    return gibson_ashby_groups


def merge_sample_metadata(existing_db: SampleDatabase, new_db: SampleDatabase) -> SampleDatabase:
    """Merge existing sample metadata with new auto-generated metadata.
    
    Preserves manually-entered properties from existing metadata while updating
    ONLY auto-generated properties from sample naming.
    
    Auto-generated properties (updated from naming):
        - architecture_type, fabrication_type (from arch_prefix)
        - num_fibers (from naming)
        - fiber_gap (from gap values in naming)
        - unit_cells_x, unit_cells_y, total_unit_cells (from PxU in naming)
    
    Preserved properties (manual or with predefined values):
        - material_name, diameter, fiber_radius (defaults, but can be manually changed)
        - height, braid_angle (manual inputs)
        - equivalent_area, volume, mass (calculated or manual)
        - effective_modulus, relative_density (from analysis or manual)
        - test_types, notes, custom_properties (manual)
    
    Args:
        existing_db: Existing SampleDatabase with manual entries
        new_db: Newly generated SampleDatabase from naming
        
    Returns:
        Merged SampleDatabase
    """
    merged_db = SampleDatabase()
    
    # Preserve representative color mapping if it exists
    if existing_db.representative_color_mapping:
        merged_db.representative_color_mapping = existing_db.representative_color_mapping
    else:
        merged_db.representative_color_mapping = new_db.representative_color_mapping
    
    # Get all sample IDs from both databases
    all_sample_ids = set(existing_db.samples.keys()) | set(new_db.samples.keys())
    
    for sample_id in sorted(all_sample_ids):
        if sample_id in new_db.samples:
            # Start with existing sample if it exists, otherwise use new
            if sample_id in existing_db.samples:
                existing_sample = existing_db.samples[sample_id]
                new_sample = new_db.samples[sample_id]
                
                # Create merged sample starting from existing
                merged_sample = SampleMetadata(
                    # Keep sample_id
                    sample_id=existing_sample.sample_id,
                    
                    # Update auto-generated properties from naming
                    architecture_type=new_sample.architecture_type,
                    fabrication_type=new_sample.fabrication_type,
                    num_fibers=new_sample.num_fibers,
                    fiber_gap=new_sample.fiber_gap,
                    unit_cells_x=new_sample.unit_cells_x,
                    unit_cells_y=new_sample.unit_cells_y,
                    total_unit_cells=new_sample.total_unit_cells,
                    
                    # Preserve all other properties from existing
                    material_name=existing_sample.material_name,
                    diameter=existing_sample.diameter,
                    fiber_radius=existing_sample.fiber_radius,
                    height=existing_sample.height,
                    braid_angle=existing_sample.braid_angle,
                    equivalent_area=existing_sample.equivalent_area,
                    volume=existing_sample.volume,
                    mass=existing_sample.mass,
                    effective_modulus=existing_sample.effective_modulus,
                    effective_modulus_std=existing_sample.effective_modulus_std,
                    supplementary_info=existing_sample.supplementary_info,
                    relative_density=existing_sample.relative_density,
                    test_types=existing_sample.test_types,
                    notes=existing_sample.notes,
                    custom_properties=existing_sample.custom_properties
                )
            else:
                # New sample - use as is
                merged_sample = new_db.samples[sample_id]
            
            merged_db.add_sample(merged_sample)
        else:
            # Sample only in existing DB - keep as is
            merged_db.add_sample(existing_db.samples[sample_id])
    
    return merged_db


def auto_generate_configs(
    plot_config_path: Path,
    roi_config_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    force_overwrite: bool = False,
    generate_analysis_config: bool = True
) -> Tuple[Path, Optional[Path]]:
    """Auto-generate sample_metadata.json and analysis_config.json from plot_config.json.
    
    Simplified version that does NOT use results.xlsx - all data from naming only.
    
    If files already exist:
    - sample_metadata.json: Merges with existing, preserving manual properties (height, E_init, etc.)
    - analysis_config.json: Only creates if doesn't exist (unless force_overwrite=True)
    
    Supports two naming conventions:
    1. Folder-based: configs/<case>/plot_config.json -> generates sample_metadata.json, analysis_config.json in same folder
    2. Legacy filename-based: <case>_plot_config.json -> generates <case>_sample_metadata.json, etc.
    
    Args:
        plot_config_path: Path to plot configuration JSON
        roi_config_path: Optional path to ROI config (if already generated)
        output_dir: Output directory (default: same as plot_config)
        force_overwrite: If True, overwrites existing files completely (default: False)
        generate_analysis_config: If True, generates analysis_config.json (default: True)
        
    Returns:
        Tuple of (sample_metadata_path, analysis_config_path or None)
    """
    plot_config_path = Path(plot_config_path)
    
    # Determine output directory
    if output_dir is None:
        output_dir = plot_config_path.parent
    else:
        output_dir = Path(output_dir)
    
    # Load plot config
    print(f"Loading plot config: {plot_config_path}")
    plot_config = PlotConfig.load_from_json(plot_config_path)
    
    # Determine naming convention and file names
    config_filename = plot_config_path.stem
    
    if config_filename == 'plot_config':
        # New structure: standard names in folder
        # configs/<case>/plot_config.json
        base_name = plot_config_path.parent.name  # Use folder name as base
        sample_metadata_filename = "sample_metadata.json"
        analysis_config_filename = "analysis_config.json"
        sample_metadata_reference = f"configs/{base_name}/sample_metadata.json"
    else:
        # Old structure: prefix-based naming
        # <case>_plot_config.json
        if config_filename.endswith('_plot_config'):
            base_name = config_filename.replace('_plot_config', '')
        else:
            base_name = config_filename
        sample_metadata_filename = f"{base_name}_sample_metadata.json"
        analysis_config_filename = f"{base_name}_analysis_config.json"
        sample_metadata_reference = f"configs/{sample_metadata_filename}"
    
    # Check if files already exist
    sample_metadata_path = output_dir / sample_metadata_filename
    analysis_config_path = output_dir / analysis_config_filename
    
    sample_metadata_exists = sample_metadata_path.exists()
    analysis_config_exists = analysis_config_path.exists()
    
    # Generate sample database from naming only
    print(f"\nGenerating sample metadata from sample naming...")
    new_sample_db = generate_sample_database_from_plot_config(plot_config)
    
    # Handle sample metadata - merge if exists
    if sample_metadata_exists and not force_overwrite:
        print(f"  Found existing {sample_metadata_filename} - merging with new data...")
        existing_db = SampleDatabase.load_from_json(sample_metadata_path)
        sample_db = merge_sample_metadata(existing_db, new_sample_db)
        print(f"  ✓ Merged {len(sample_db.samples)} sample types")
        print(f"  ✓ Preserved manual properties (height, braid_angle, diameter)")
    else:
        sample_db = new_sample_db
        if force_overwrite and sample_metadata_exists:
            print(f"  Force overwrite enabled - replacing existing file")
    
    # Save sample metadata
    sample_db.save_to_json(sample_metadata_path)
    action = "Updated" if sample_metadata_exists and not force_overwrite else "Saved"
    print(f"✓ {action}: {sample_metadata_path}")
    print(f"  Extracted {len(sample_db.samples)} sample types from naming")
    if not sample_metadata_exists or force_overwrite:
        print(f"  ⚠️  Heights and measured properties require manual input!")
    
    # Handle analysis config - only generate if requested
    if generate_analysis_config:
        if analysis_config_exists and not force_overwrite:
            print(f"\n✓ Using existing {analysis_config_filename}")
            print(f"  (Use --force-overwrite to regenerate)")
        else:
            # Generate analysis config with appropriate paths
            print(f"\nGenerating analysis config from plot config...")
            
            # Extract sample types and materials
            sample_types = extract_sample_types_from_plot_config(plot_config)
            sample_materials = {stype: get_material_for_type(stype, plot_config) for stype in sample_types}
            
            # Determine data folder for CSVs
            data_folder_csvs = f"{plot_config.data_folder}/csvs"
            
            # Create basic analysis config dict
            analysis_config_dict = {
                "data_folder": data_folder_csvs,
                "output_folder": "results_analysis_2",
                "material_config_path": "configs/material_properties.json",
                "sample_metadata_path": sample_metadata_reference,
                "sample_materials": sample_materials,
                "column_mappings": {
                    "strain": "(mm/mm)",
                    "load": "(N normalized)",
                    "stress": "(N/mm2)",
                    "displacement": "(mm)",
                    "time": "(s)"
                },
                "test_types": ["Breakage", "Cycle", "MultiCycles"],
                "generate_diagnostic_plots": True,
                "export_formats": ["excel", "json"],
                "plot_format": "jpeg",
                "plot_dpi": 300,
                "diagnostic_plot_format": "png",
                "diagnostic_plot_dpi": 300,
                "font_config": {
                    "family": "Helvetica",
                    "title_size": 14,
                    "label_size": 14,
                    "legend_size": 12,
                    "tick_size": 12,
                    "legend_size": 12
                }
            }
            
            # Save analysis config
            with open(analysis_config_path, 'w') as f:
                json.dump(analysis_config_dict, f, indent=2)
            action = "Regenerated" if analysis_config_exists else "Saved"
            print(f"✓ {action}: {analysis_config_path}")
            print(f"  Sample materials: {len(sample_materials)} types")
    else:
        analysis_config_path = None
        print(f"\nSkipping analysis config generation (will be generated after ROI selection)")
    
    # Print next steps based on whether ROI config was provided  
    print(f"\n⚠️  Next steps:")
    if sample_metadata_exists and not force_overwrite:
        print(f"  1. ✓ Sample metadata updated (manual properties preserved)")
    else:
        print(f"  1. Edit {sample_metadata_filename} to add heights and measured properties")
    
    if roi_config_path is None:
        if config_filename == 'plot_config':
            roi_ref = "roi_config.json"
        else:
            roi_ref = f"{base_name}_roi_config.json"
        print(f"  2. Run ROI selector to generate {roi_ref}")
        print(f"  3. Run analysis: python run_analysis.py --config {analysis_config_filename}")
    else:
        print(f"  2. ✓ ROI config already available: {roi_config_path.name}")
        print(f"  3. Run analysis: python run_analysis.py --config {analysis_config_filename}")
    
    return sample_metadata_path, analysis_config_path


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Auto-generate sample_metadata.json and analysis_config.json from plot_config.json'
    )
    parser.add_argument(
        '--plot-config',
        required=True,
        help='Path to plot configuration JSON (e.g., configs/case-1/plot_config.json)'
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Output directory for generated configs (default: same as plot_config)'
    )
    
    args = parser.parse_args()
    
    plot_config_path = Path(args.plot_config)
    output_dir = Path(args.output_dir) if args.output_dir else None
    
    print("="*60)
    print("Auto-Config Generator (Simplified)")
    print("="*60)
    print(f"\nInput: {plot_config_path}")
    
    sample_metadata_path, analysis_config_path = auto_generate_configs(
        plot_config_path,
        output_dir
    )
    
    print("\n" + "="*60)
    print("Auto-generation Complete!")
    print("="*60)
    print(f"\nGenerated files:")
    print(f"  1. {sample_metadata_path}")
    print(f"  2. {analysis_config_path}")
