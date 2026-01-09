"""
Interactive ROI Selector for E_init Extraction
==============================================

Interactive matplotlib-based tool to define strain regions of interest (ROI) 
for extracting initial modulus (E_init) from test curves.

Features:
- Two modes: per-sample-type (all samples share ROI) or per-sample (individual ROI)
- Plots all Breakage and Cycle curves for a sample type
- Interactive vertical line markers for ROI boundaries
- Text input dialog for precise margin adjustment
- Update and Complete buttons for workflow control
- Generates roi_config.json with em_start/em_end per type or per sample
- Automatically integrates into run_plotting.py workflow

Usage:
    from metatextile_mechanalyzer.core.interactive_roi_selector import InteractiveROISelector
    
    # Per-sample-type mode (default)
    selector = InteractiveROISelector(data_folder="data/<case>/output", 
                                      sample_types=["AL6-4x4", "W6_100"],
                                      mode="per_type")
    roi_config = selector.run()
    
    # Per-sample mode
    selector = InteractiveROISelector(data_folder="data/<case>/output", 
                                      sample_types=["AL6-4x4", "W6_100"],
                                      mode="per_sample")
    roi_config = selector.run()

Author: Textile Data Treatment System
Date: 2025-11-27
"""

import json
import re
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import sys
import argparse
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


class InteractiveROISelector:
    """Interactive tool for selecting ROI boundaries for E_init extraction"""
    
    def __init__(self, data_folder: str, sample_types: List[str], 
                 output_path: str = None, mode: str = "per_type",
                 metadata_path: str = None, e_init_method: str = 'endpoints'):
        """
        Initialize the ROI selector.
        
        Args:
            data_folder: Path to parent data folder containing sample type subdirectories
            sample_types: List of sample type names to process
            output_path: Optional path for roi_config.json (default: configs/roi_config.json)
            mode: "per_type" (one ROI per sample type) or "per_sample" (individual ROI per sample)
            metadata_path: Path to sample_metadata.json for loading equivalent_area and saving E_init
            e_init_method: Method for E_init calculation - 'endpoints' (default) or 'regression'
        """
        self.data_folder = Path(data_folder)
        self.sample_types = sample_types
        self.output_path = output_path or "configs/roi_config.json"
        self.mode = mode  # "per_type" or "per_sample"
        self.metadata_path = metadata_path
        self.e_init_method = e_init_method  # 'endpoints' or 'regression'
        
        # Storage for ROI boundaries and E_init results
        self.roi_config = {}
        self.e_init_results = {}  # Store E_init per sample/type
        
        # Load sample metadata for equivalent_area
        self.sample_metadata = {}
        if metadata_path:
            self._load_sample_metadata()
        
        # Default ROI values
        self.default_em_start = 0.01
        self.default_em_end = 0.03
        
        # Current type and sample being edited
        self.current_type_idx = 0
        self.current_sample_idx = 0  # For per_sample mode
        self.current_samples = []  # List of samples for current type
        self.current_em_start = self.default_em_start
        self.current_em_end = self.default_em_end
        self.current_data_list = []  # Store current plotted data
        
        # Matplotlib objects
        self.fig = None
        self.ax = None
        self.ax_stats = None  # Stats text box
        self.line_start = None
        self.line_end = None
        self.fit_lines = []  # Store fit line objects
        self.text_start = None
        self.text_end = None
        self.btn_update = None
        self.btn_save = None
        self.btn_next = None
    
    def _load_sample_metadata(self):
        """Load sample metadata from JSON file to get equivalent_area."""
        try:
            with open(self.metadata_path, 'r') as f:
                metadata_json = json.load(f)
            
            # Extract equivalent_area for each sample type
            if 'samples' in metadata_json:
                for sample_id, data in metadata_json['samples'].items():
                    self.sample_metadata[sample_id] = {
                        'equivalent_area': data.get('equivalent_area'),
                        'height': data.get('height'),
                        'diameter': data.get('diameter')
                    }
            print(f"✓ Loaded metadata for {len(self.sample_metadata)} sample types")
        except Exception as e:
            print(f"Warning: Could not load sample metadata: {e}")
            print("  E_init calculation will be skipped")
    
    def _calculate_e_init(self, strain: np.ndarray, load: np.ndarray, 
                         equivalent_area: float, em_start: float, em_end: float,
                         method: str = 'endpoints') -> Optional[Dict]:
        """Calculate E_init for given data and ROI.
        
        Args:
            strain: Strain array
            load: Normalized load array (N)
            equivalent_area: Equivalent cross-sectional area (mm²)
            em_start: ROI start strain
            em_end: ROI end strain
            method: Calculation method - 'endpoints' (default) or 'regression'
            
        Returns:
            Dictionary with E_init, R², and fit data or None if calculation fails
        """
        try:
            if equivalent_area is None or equivalent_area <= 0:
                return None
            
            # Calculate stress (MPa)
            stress = load / equivalent_area
            
            # Extract ROI data
            mask = (strain >= em_start) & (strain <= em_end)
            strain_roi = strain[mask]
            stress_roi = stress[mask]
            
            # Filter to only include loading (monotonically increasing) portion
            # Find the maximum stress index in ROI - everything after that is unloading
            max_stress_idx = np.argmax(stress_roi)
            # Only keep data up to and including the maximum stress point
            strain_roi = strain_roi[:max_stress_idx + 1]
            stress_roi = stress_roi[:max_stress_idx + 1]
            
            # Debug: Check data
            print(f"    ROI data - strain range: [{strain_roi.min():.4f}, {strain_roi.max():.4f}], stress range: [{stress_roi.min():.2f}, {stress_roi.max():.2f}] MPa")
            
            # Need at least 2 points
            if len(strain_roi) < 2:
                return None
            
            if method == 'endpoints':
                # Calculate E_init using points closest to ROI boundaries (more robust for noisy data)
                # Find indices of points closest to em_start and em_end
                idx_start = np.argmin(np.abs(strain_roi - em_start))
                idx_end = np.argmin(np.abs(strain_roi - em_end))
                
                strain_start = strain_roi[idx_start]
                strain_end = strain_roi[idx_end]
                stress_start = stress_roi[idx_start]
                stress_end = stress_roi[idx_end]
                
                # Calculate slope directly from the two endpoint values
                delta_strain = strain_end - strain_start
                delta_stress = stress_end - stress_start
                
                if abs(delta_strain) < 1e-10:
                    return None
                
                E_init = delta_stress / delta_strain
                intercept = stress_start - E_init * strain_start
                
                # Calculate R² for the two-point line against all ROI data
                y_pred_all = E_init * strain_roi + intercept
                r_squared = r2_score(stress_roi, y_pred_all)
                
                print(f"    Endpoints method: E_init={E_init:.2f} MPa, R²={r_squared:.4f} (using {len(strain_roi)} points)")
                
                # For visualization: draw straight line between actual start and end points
                # This ensures the line matches the actual data points used for calculation
                strain_fit = np.array([strain_start, strain_end])
                fitted_stress = np.array([stress_start, stress_end])
                
            else:  # method == 'regression'
                # Traditional linear regression using all points
                if len(strain_roi) < 3:
                    return None
                
                X = strain_roi.reshape(-1, 1)
                y = stress_roi
                
                model = LinearRegression()
                model.fit(X, y)
                
                E_init = float(model.coef_[0])  # Slope = modulus
                intercept = float(model.intercept_)
                
                # Calculate R²
                y_pred = model.predict(X)
                r_squared = r2_score(y, y_pred)
                
                print(f"    Regression method: E_init={E_init:.2f} MPa, intercept={intercept:.4f}, R²={r_squared:.4f} (using {len(strain_roi)} points)")
                
                # For visualization: use actual first and last points of ROI
                # Find points closest to ROI boundaries
                idx_start = np.argmin(np.abs(strain_roi - em_start))
                idx_end = np.argmin(np.abs(strain_roi - em_end))
                
                strain_start = strain_roi[idx_start]
                strain_end = strain_roi[idx_end]
                stress_start = stress_roi[idx_start]
                
                # Create line: start at first actual point, use E_init slope to reach end strain
                strain_fit = np.array([strain_start, strain_end])
                stress_end_fit = stress_start + E_init * (strain_end - strain_start)
                fitted_stress = np.array([stress_start, stress_end_fit])
            
            return {
                'E_init': E_init,
                'r_squared': r_squared,
                'intercept': intercept,
                'strain_fit': strain_fit,
                'fitted_stress': fitted_stress,
                'num_points': len(strain_roi),
                'method': method
            }
            
        except Exception as e:
            print(f"    Warning: E_init calculation failed: {e}")
            return None
    
    def _extract_sample_type(self, sample_name: str) -> str:
        """Extract sample type from full sample name (remove -# part)."""
        if '-#' in sample_name:
            return sample_name.split('-#')[0]
        return sample_name
    
    def _calculate_e_init_for_current_data(self) -> Dict[str, Dict]:
        """Calculate E_init for all currently plotted curves.
        
        Returns:
            Dictionary mapping sample_name to E_init results
        """
        results = {}
        
        print(f"\n  Calculating E_init for {len(self.current_data_list)} curves:")
        
        for label, df, sample_name in self.current_data_list:
            # Get sample type
            sample_type = self._extract_sample_type(sample_name)
            
            # Get equivalent area
            metadata = self.sample_metadata.get(sample_type)
            if not metadata or not metadata.get('equivalent_area'):
                print(f"    {sample_name}: No metadata/equivalent_area found")
                continue
            
            equivalent_area = metadata['equivalent_area']
            
            print(f"    {sample_name} (type: {sample_type}, area: {equivalent_area} mm²):")
            
            # Get data
            strain = df['(mm/mm)'].values
            load = df['(N normalized)'].values
            
            # Calculate E_init using configured method
            result = self._calculate_e_init(strain, load, equivalent_area, 
                                           self.current_em_start, self.current_em_end,
                                           method=self.e_init_method)
            
            if result:
                results[sample_name] = result
        
        return results
        
    def load_test_data(self, sample_type: str, specific_sample: str = None) -> List[Tuple[str, pd.DataFrame]]:
        """
        Load all Breakage and Cycle test CSVs for a sample type.
        
        For Breakage tests: Load truncated curves to max cycle strains plus a tolerance
        For Cycle tests: Load all cycle curves
        
        Args:
            sample_type: Name of the sample type (e.g., "AL6-4x4", "W6_100")
            specific_sample: If provided (per_sample mode), only load this specific sample
            
        Returns:
            List of tuples (label, dataframe, sample_name)
        """
        data_list = []
        
        # CSV files are in data_folder/csvs/Breakage and data_folder/csvs/Cycle
        csvs_folder = self.data_folder / "csvs"
        
        if not csvs_folder.exists():
            print(f"Warning: csvs folder not found: {csvs_folder}")
            return data_list
        
        print(f"Loading data for type: {sample_type}" + (f" (sample: {specific_sample})" if specific_sample else ""))
        print(f"Searching in: {csvs_folder}")
        
        # Load Cycle tests first (to determine max strain for truncation)
        cycle_folder = csvs_folder / "Cycle"
        max_cycle_strain = 0
        cycle_count = 0
        
        # First pass: find maximum cycle strain across all samples of this type
        if cycle_folder.exists():
            for csv_file in sorted(cycle_folder.glob("*.csv")):
                filename_base = csv_file.stem.replace('-results', '')
                
                # Extract sample type (everything before -#)
                if '-#' in filename_base:
                    file_sample_type = filename_base.split('-#')[0]
                    sample_name = filename_base
                else:
                    file_sample_type = re.sub(r'_ensayo\d+$', '', filename_base)
                    file_sample_type = re.sub(r'_test\d+$', '', file_sample_type)
                    sample_name = filename_base
                
                # For max_cycle_strain, use all samples of this type (not filtered by specific_sample)
                if file_sample_type == sample_type:
                    try:
                        df = pd.read_csv(csv_file)
                        if '(mm/mm)' in df.columns:
                            max_strain = df['(mm/mm)'].max()
                            max_cycle_strain = max(max_cycle_strain, max_strain)
                    except Exception as e:
                        print(f"Error reading {csv_file}: {e}")
        
        # Second pass: load cycles (no truncation for cycles), add to data_list
        # But only for the specific sample if in per_sample mode
        if cycle_folder.exists():
            for csv_file in sorted(cycle_folder.glob("*.csv")):
                filename_base = csv_file.stem.replace('-results', '')
                
                if '-#' in filename_base:
                    file_sample_type = filename_base.split('-#')[0]
                    sample_name = filename_base
                else:
                    file_sample_type = re.sub(r'_ensayo\d+$', '', filename_base)
                    file_sample_type = re.sub(r'_test\d+$', '', file_sample_type)
                    sample_name = filename_base
                
                if file_sample_type == sample_type:
                    if specific_sample is None or sample_name == specific_sample:
                        try:
                            df = pd.read_csv(csv_file)
                            if '(mm/mm)' in df.columns and '(N normalized)' in df.columns:
                                label = f"Cycle: {csv_file.stem.replace('-results', '')}"
                                data_list.append((label, df, sample_name))
                                cycle_count += 1
                        except Exception as e:
                            print(f"Error loading {csv_file}: {e}")
        
        print(f"  Found {cycle_count} Cycle files")
        print(f"  Max cycle strain: {max_cycle_strain:.4f}")
        
        # Load Breakage tests (truncated to max cycle strain)
        breakage_folder = csvs_folder / "Breakage"
        breakage_count = 0
        if breakage_folder.exists():
            for csv_file in sorted(breakage_folder.glob("*.csv")):
                # Extract sample type from filename (everything before -#)
                # Remove any trailing test identifiers like _ensayo1, _test1, etc.
                filename_base = csv_file.stem.replace('-results', '')
                
                # Split by -# to get the part before sample number
                if '-#' in filename_base:
                    file_sample_type = filename_base.split('-#')[0]
                    sample_name = filename_base  # Full sample name
                else:
                    # If no -# found, try to extract type carefully
                    # Remove _ensayoX, _testX patterns
                    file_sample_type = re.sub(r'_ensayo\d+$', '', filename_base)
                    file_sample_type = re.sub(r'_test\d+$', '', file_sample_type)
                    sample_name = filename_base
                
                # Filter by sample type and optionally by specific sample
                if file_sample_type == sample_type:
                    if specific_sample is None or sample_name == specific_sample:
                        try:
                            df = pd.read_csv(csv_file)
                            if '(mm/mm)' in df.columns and '(N normalized)' in df.columns:
                                # Truncate Breakage to max cycle strain + 5% tolerance
                                if max_cycle_strain > 0:
                                    offset = max_cycle_strain * 0.05
                                    truncate_strain = max_cycle_strain + offset
                                    df_truncated = df[df['(mm/mm)'] <= truncate_strain].copy()
                                    print(f"  Truncating Breakage curves to: {truncate_strain:.4f}")
                                else:
                                    df_truncated = df
                                
                                label = f"Breakage: {csv_file.stem.replace('-results', '')}"
                                data_list.append((label, df_truncated, sample_name))
                                breakage_count += 1
                        except Exception as e:
                            print(f"Error loading {csv_file}: {e}")
        
        print(f"  Found {breakage_count} Breakage files")
        
        return data_list
    
    def get_samples_for_type(self, sample_type: str) -> List[str]:
        """Get list of unique sample names for a sample type, prioritizing samples with Cycle tests"""
        data_list = self.load_test_data(sample_type)
        samples = set()
        cycle_samples = set()
        
        for label, df, sample_name in data_list:
            samples.add(sample_name)
            if label.startswith("Cycle"):
                cycle_samples.add(sample_name)
        
        # Sort: samples with Cycle tests first, then others
        cycle_first = sorted(cycle_samples)
        other_samples = sorted(samples - cycle_samples)
        
        return cycle_first + other_samples
    
    def plot_type(self, sample_type: str, specific_sample: str = None):
        """Plot all curves for a sample type with ROI markers and E_init fits
        
        Args:
            sample_type: The sample type to plot
            specific_sample: If provided (per_sample mode), only plot this sample
        """
        print(f"\n=== Plotting type: {sample_type} ===")
        
        # Clear previous plot
        if self.ax is not None:
            self.ax.clear()
        
        # Reset line references and stats textbox
        self.line_start = None
        self.line_end = None
        self.fit_lines = []
        self.stats_textbox = None
        
        # Load data
        data_list = self.load_test_data(sample_type, specific_sample)
        self.current_data_list = data_list  # Store for E_init calculation
        
        print(f"Loaded {len(data_list)} curves for {sample_type}")
        
        if not data_list:
            print(f"No data found for type '{sample_type}'" + (f" sample '{specific_sample}'" if specific_sample else "") + " - skipping")
            # Still initialize ROI config with defaults
            config_key = specific_sample if self.mode == "per_sample" and specific_sample else sample_type
            if config_key not in self.roi_config:
                self.roi_config[config_key] = {
                    'em_start': self.default_em_start,
                    'em_end': self.default_em_end
                }
            return
        
        # Plot all curves (stress-strain if metadata available, otherwise load-strain)
        for label, df, sname in data_list:
            strain = df['(mm/mm)']
            load = df['(N normalized)']
            
            # Try to get stress from equivalent_area
            sample_type = self._extract_sample_type(sname)
            metadata = self.sample_metadata.get(sample_type)
            
            if metadata and metadata.get('equivalent_area'):
                # Plot stress-strain
                equivalent_area = metadata['equivalent_area']
                stress = load / equivalent_area
                y_data = stress
                y_label_stored = 'stress'
            else:
                # Fallback to load-strain
                y_data = load
                y_label_stored = 'load'
            
            self.ax.plot(strain, y_data, alpha=0.6, linewidth=1.5, label=label)
        
        # Get or create ROI for this type/sample
        config_key = specific_sample if self.mode == "per_sample" and specific_sample else sample_type
        if config_key not in self.roi_config:
            self.roi_config[config_key] = {
                'em_start': self.default_em_start,
                'em_end': self.default_em_end
            }
        
        self.current_em_start = self.roi_config[config_key]['em_start']
        self.current_em_end = self.roi_config[config_key]['em_end']
        
        print(f"Using ROI for {config_key}: [{self.current_em_start:.4f}, {self.current_em_end:.4f}]")
        
        # Plot ROI boundaries
        ylim = self.ax.get_ylim()
        self.line_start = self.ax.axvline(x=self.current_em_start, color='red', 
                                          linestyle='--', linewidth=2, label='ROI Start')
        self.line_end = self.ax.axvline(x=self.current_em_end, color='green', 
                                        linestyle='--', linewidth=2, label='ROI End')
        
        # Calculate and plot E_init fits
        self._plot_e_init_fits()
        
        # Labels and formatting
        self.ax.set_xlabel('Strain (mm/mm)', fontsize=12)
        
        # Determine y-label based on whether we have metadata
        if self.sample_metadata:
            self.ax.set_ylabel('Stress (MPa)', fontsize=12)
        else:
            self.ax.set_ylabel('Load (N)', fontsize=12)
        
        if self.mode == "per_sample" and specific_sample:
            title = f'ROI Selection for Sample: {specific_sample}\n(Breakage & Cycle Tests - with E_init fits)'
        else:
            title = f'ROI Selection for {sample_type}\n(Breakage & Cycle Tests - with E_init fits)'
        
        self.ax.set_title(title, fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper left', fontsize=7, ncol=2)
        self.ax.grid(True, alpha=0.3)
        
        # Shade ROI region (mark it so it can be removed later)
        span = self.ax.axvspan(self.current_em_start, self.current_em_end, 
                              alpha=0.1, color='yellow', zorder=0)
        span._roi_span = True
        
        self.fig.canvas.draw_idle()
    
    def _plot_e_init_fits(self):
        """Calculate and plot E_init linear fits for all current curves."""
        # Clear previous fit lines
        for line in self.fit_lines:
            line.remove()
        self.fit_lines = []
        
        # Calculate E_init for all curves
        e_init_results = self._calculate_e_init_for_current_data()
        
        if not e_init_results:
            # No E_init calculated (missing metadata)
            return
        
        # Plot fit lines (directly as stress since we're plotting stress-strain)
        colors = plt.cm.rainbow(np.linspace(0, 1, len(e_init_results)))
        
        for idx, (sample_name, result) in enumerate(e_init_results.items()):
            # Plot fit line as smooth line from em_start to em_end
            fit_line, = self.ax.plot(result['strain_fit'], result['fitted_stress'], 
                                    '--', linewidth=2.5, color=colors[idx],
                                    alpha=0.8,
                                    label=f"{sample_name}: E_init={result['E_init']:.1f} MPa (R²={result['r_squared']:.3f})")
            self.fit_lines.append(fit_line)
        
        # Update E_init stats text
        self._update_e_init_stats(e_init_results)
    
    def _update_e_init_stats(self, e_init_results: Dict[str, Dict]):
        """Update statistics text box with E_init values."""
        if not e_init_results:
            stats_text = "E_init: Not calculated\n(metadata not available)"
        else:
            # Calculate statistics
            e_init_values = [r['E_init'] for r in e_init_results.values()]
            r_squared_values = [r['r_squared'] for r in e_init_results.values()]
            
            median_e = np.median(e_init_values)
            std_e = np.std(e_init_values)
            median_r2 = np.median(r_squared_values)
            
            stats_text = (
                f"E_init Statistics (n={len(e_init_values)}):\n"
                f"  Median: {median_e:.2f} MPa\n"
                f"  Std Dev: {std_e:.2f} MPa\n"
                f"  Median R²: {median_r2:.4f}\n"
                f"  Range: [{min(e_init_values):.1f}, {max(e_init_values):.1f}] MPa"
            )
        
        # Display in text box on plot (top-right to avoid overlapping input boxes)
        if self.stats_textbox is not None:
            self.stats_textbox.set_visible(False)
        
        self.stats_textbox = self.ax.text(0.98, 0.98, stats_text,
                                          transform=self.ax.transAxes,
                                          fontsize=9,
                                          verticalalignment='top',
                                          horizontalalignment='right',
                                          bbox=dict(boxstyle='round', facecolor='wheat', 
                                                   alpha=0.9, edgecolor='black'))
    
    def update_roi(self, event=None):
        """Update ROI markers and E_init fits based on text input"""
        try:
            new_start = float(self.text_start.text)
            new_end = float(self.text_end.text)
            
            if new_start >= new_end:
                print("Error: start must be < end")
                return
            
            self.current_em_start = new_start
            self.current_em_end = new_end
            
            # Update ROI lines
            if self.line_start:
                self.line_start.set_xdata([new_start, new_start])
            if self.line_end:
                self.line_end.set_xdata([new_end, new_end])
            
            # Update shaded region - remove old and add new
            for patch in self.ax.patches:
                if hasattr(patch, '_roi_span'):
                    patch.remove()
            
            span = self.ax.axvspan(new_start, new_end, alpha=0.1, color='yellow', zorder=0)
            span._roi_span = True  # Mark it for future removal
            
            # Recalculate and replot E_init fits with new ROI
            self._plot_e_init_fits()
            
            self.fig.canvas.draw_idle()
            print(f"ROI updated: Start={new_start:.4f}, End={new_end:.4f}")
            
        except ValueError:
            print("Error: Please enter valid numbers")
    
    def save_current_roi(self, event=None):
        """Save current ROI and E_init for this type/sample and move to next or complete"""
        
        # Calculate E_init for current ROI
        e_init_results = self._calculate_e_init_for_current_data()
        
        if self.mode == "per_type":
            # Per-type mode: one ROI per sample type
            current_type = self.sample_types[self.current_type_idx]
            self.roi_config[current_type] = {
                'em_start': self.current_em_start,
                'em_end': self.current_em_end
            }
            
            # Store E_init results for this type
            if e_init_results:
                self.e_init_results[current_type] = e_init_results
            
            print(f"✓ Saved ROI for {current_type}: [{self.current_em_start:.4f}, {self.current_em_end:.4f}]")
            if e_init_results:
                e_vals = [r['E_init'] for r in e_init_results.values()]
                print(f"  E_init: {np.median(e_vals):.2f} ± {np.std(e_vals):.2f} MPa (n={len(e_vals)})")
            
            # Move to next type
            self.current_type_idx += 1
            if self.current_type_idx < len(self.sample_types):
                next_type = self.sample_types[self.current_type_idx]
                print(f"\n→ Moving to next type: {next_type}")
                self.plot_type(next_type)
                # Update text boxes with new default values
                self.text_start.set_val(str(self.roi_config.get(next_type, {}).get('em_start', self.default_em_start)))
                self.text_end.set_val(str(self.roi_config.get(next_type, {}).get('em_end', self.default_em_end)))
            else:
                print("\n✓ All types completed!")
                self.finalize_and_save()
        
        elif self.mode == "per_sample":
            # Per-sample mode: individual ROI per sample
            current_sample = self.current_samples[self.current_sample_idx]
            self.roi_config[current_sample] = {
                'em_start': self.current_em_start,
                'em_end': self.current_em_end
            }
            
            # Store E_init results for this sample
            if e_init_results:
                self.e_init_results[current_sample] = e_init_results
            
            print(f"✓ Saved ROI for {current_sample}: [{self.current_em_start:.4f}, {self.current_em_end:.4f}]")
            if e_init_results:
                e_vals = [r['E_init'] for r in e_init_results.values()]
                if e_vals:
                    print(f"  E_init: {np.median(e_vals):.2f} ± {np.std(e_vals):.2f} MPa (n={len(e_vals)})")
            
            # Move to next sample in current type
            self.current_sample_idx += 1
            if self.current_sample_idx < len(self.current_samples):
                next_sample = self.current_samples[self.current_sample_idx]
                current_type = self.sample_types[self.current_type_idx]
                print(f"\n→ Moving to next sample: {next_sample}")
                self.plot_type(current_type, next_sample)
                # Update text boxes
                self.text_start.set_val(str(self.roi_config.get(next_sample, {}).get('em_start', self.default_em_start)))
                self.text_end.set_val(str(self.roi_config.get(next_sample, {}).get('em_end', self.default_em_end)))
            else:
                # All samples in current type done, move to next type
                self.current_type_idx += 1
                if self.current_type_idx < len(self.sample_types):
                    next_type = self.sample_types[self.current_type_idx]
                    print(f"\n→ Moving to next type: {next_type}")
                    self.current_samples = self.get_samples_for_type(next_type)
                    self.current_sample_idx = 0
                    if self.current_samples:
                        first_sample = self.current_samples[0]
                        self.plot_type(next_type, first_sample)
                        self.text_start.set_val(str(self.roi_config.get(first_sample, {}).get('em_start', self.default_em_start)))
                        self.text_end.set_val(str(self.roi_config.get(first_sample, {}).get('em_end', self.default_em_end)))
                    else:
                        # No samples found for this type, skip to next
                        self.save_current_roi(event)
                else:
                    print("\n✓ All types and samples completed!")
                    self.finalize_and_save()
    
    def finalize_and_save(self):
        """Save ROI config and E_init to files, then close"""
        # Save ROI config to JSON
        output_file = Path(self.output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Structure the config based on mode
        if self.mode == "per_type":
            config_to_save = {
                "mode": "per_type",
                "roi_boundaries": self.roi_config
            }
        else:  # per_sample
            config_to_save = {
                "mode": "per_sample",
                "roi_boundaries": self.roi_config
            }
        
        with open(output_file, 'w') as f:
            json.dump(config_to_save, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"ROI Configuration saved to: {output_file}")
        print(f"Mode: {self.mode}")
        print(f"{'='*60}")
        print("\nConfiguration:")
        for key, roi in self.roi_config.items():
            print(f"  {key}: [{roi['em_start']:.4f}, {roi['em_end']:.4f}]")
        print(f"{'='*60}\n")
        
        # Save E_init to sample metadata
        if self.e_init_results and self.metadata_path:
            self._save_e_init_to_metadata()
        
        plt.close(self.fig)
    
    def _save_e_init_to_metadata(self):
        """Save E_init statistics to sample_metadata.json."""
        try:
            # Load existing metadata
            with open(self.metadata_path, 'r') as f:
                metadata = json.load(f)
            
            print("\n" + "="*60)
            print("Saving E_init to sample_metadata.json")
            print("="*60)
            
            # Aggregate E_init by sample type
            type_e_init = {}
            
            if self.mode == "per_type":
                # Group results by type
                for sample_type, results in self.e_init_results.items():
                    e_vals = [r['E_init'] for r in results.values()]
                    r2_vals = [r['r_squared'] for r in results.values()]
                    
                    if e_vals:
                        type_e_init[sample_type] = {
                            'median': float(np.median(e_vals)),
                            'std': float(np.std(e_vals)),
                            'values': [float(v) for v in e_vals],
                            'n_samples': len(e_vals),
                            'median_r_squared': float(np.median(r2_vals)),
                            'roi': [self.roi_config[sample_type]['em_start'], 
                                   self.roi_config[sample_type]['em_end']]
                        }
            
            else:  # per_sample mode
                # Need to group by type first
                sample_to_type = {}
                for sample_name in self.e_init_results.keys():
                    sample_type = self._extract_sample_type(sample_name)
                    if sample_type not in sample_to_type:
                        sample_to_type[sample_type] = []
                    sample_to_type[sample_type].append(sample_name)
                
                # Aggregate by type
                for sample_type, sample_names in sample_to_type.items():
                    all_e_vals = []
                    all_r2_vals = []
                    all_rois = []
                    
                    for sample_name in sample_names:
                        if sample_name in self.e_init_results:
                            results = self.e_init_results[sample_name]
                            e_vals = [r['E_init'] for r in results.values()]
                            r2_vals = [r['r_squared'] for r in results.values()]
                            all_e_vals.extend(e_vals)
                            all_r2_vals.extend(r2_vals)
                            
                            if sample_name in self.roi_config:
                                all_rois.append([self.roi_config[sample_name]['em_start'],
                                               self.roi_config[sample_name]['em_end']])
                    
                    if all_e_vals:
                        type_e_init[sample_type] = {
                            'median': float(np.median(all_e_vals)),
                            'std': float(np.std(all_e_vals)),
                            'values': [float(v) for v in all_e_vals],
                            'n_samples': len(all_e_vals),
                            'median_r_squared': float(np.median(all_r2_vals)),
                            'roi': all_rois[0] if all_rois else [0, 0]  # Use first ROI as representative
                        }
            
            # Update metadata with E_init values
            if 'samples' in metadata:
                for sample_type, e_init_data in type_e_init.items():
                    if sample_type in metadata['samples']:
                        # Primary properties
                        metadata['samples'][sample_type]['effective_modulus'] = e_init_data['median']
                        metadata['samples'][sample_type]['effective_modulus_std'] = e_init_data['std']
                        
                        # Supplementary properties for secondary information
                        metadata['samples'][sample_type]['supplementary_info'] = metadata['samples'][sample_type].get('supplementary_info', {})
                        metadata['samples'][sample_type]['supplementary_info']['e_init_individual_values'] = e_init_data['values']
                        metadata['samples'][sample_type]['supplementary_info']['e_init_n_samples'] = e_init_data['n_samples']
                        metadata['samples'][sample_type]['supplementary_info']['e_init_extraction_method'] = 'roi_linear_fit'
                        metadata['samples'][sample_type]['supplementary_info']['e_init_roi'] = e_init_data['roi']
                        metadata['samples'][sample_type]['supplementary_info']['e_init_median_r_squared'] = e_init_data['median_r_squared']
                        
                        print(f"  {sample_type}: E_init = {e_init_data['median']:.2f} ± {e_init_data['std']:.2f} MPa (n={e_init_data['n_samples']})")
                        print(f"    Individual values: {[f'{v:.1f}' for v in e_init_data['values']]}")

            
            # Save updated metadata
            with open(self.metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"✓ E_init saved to: {self.metadata_path}")
            print("="*60 + "\n")
            
        except Exception as e:
            print(f"\nWarning: Could not save E_init to metadata: {e}")
            import traceback
            traceback.print_exc()
    
    def run(self) -> Dict:
        """
        Run the interactive ROI selector.
        
        Returns:
            Dictionary with ROI configuration
        """
        if not self.sample_types:
            print("Error: No sample types provided")
            return {}
        
        print("\n" + "="*70)
        print("Interactive ROI Selector for E_init Extraction")
        print(f"Mode: {self.mode.upper().replace('_', ' ')}")
        print("="*70)
        print(f"Sample types to process: {', '.join(self.sample_types)}")
        print("="*70 + "\n")
        
        # For per_sample mode, get samples for first type
        if self.mode == "per_sample":
            self.current_samples = self.get_samples_for_type(self.sample_types[0])
            if not self.current_samples:
                print(f"Warning: No samples found for type {self.sample_types[0]}")
                return {}
            print(f"Samples for {self.sample_types[0]}: {', '.join(self.current_samples)}\n")
        
        # Create figure
        self.fig, self.ax = plt.subplots(figsize=(14, 9))
        plt.subplots_adjust(bottom=0.25, top=0.94, left=0.08, right=0.96)
        
        # Create text input boxes with better positioning
        ax_text_start = plt.axes([0.15, 0.12, 0.15, 0.04])
        ax_text_end = plt.axes([0.35, 0.12, 0.15, 0.04])
        
        self.text_start = TextBox(ax_text_start, 'ROI Start:', initial=str(self.default_em_start))
        self.text_end = TextBox(ax_text_end, 'ROI End:', initial=str(self.default_em_end))
        
        # Create buttons with better styling
        ax_update = plt.axes([0.55, 0.12, 0.12, 0.04])
        ax_save = plt.axes([0.70, 0.12, 0.15, 0.04])
        
        self.btn_update = Button(ax_update, 'Update ROI', color='#66BBC9', hovercolor='#4A9DAA')
        self.btn_save = Button(ax_save, 'Save & Next ➜', color='#A8D5BA', hovercolor='#8BBE9E')
        
        # Connect button callbacks
        self.btn_update.on_clicked(self.update_roi)
        self.btn_save.on_clicked(self.save_current_roi)
        
        # Enhanced instructions with better formatting
        if self.mode == "per_type":
            instruction_text = (
                "INSTRUCTIONS (Per-Type Mode):\n"
                "1. Review plotted curves: All samples of the type (Breakage + Cycle)\n"
                "2. E_init fits shown as dashed lines with values in legend\n"
                "3. Statistics box shows median, std, and R² for E_init\n"
                "4. Enter strain values for ROI boundaries in the text boxes\n"
                "5. Click 'Update ROI' to recalculate E_init and preview fit\n"
                "6. Click 'Save & Next ➜' to confirm and move to next type\n"
                "7. E_init values saved automatically to sample_metadata.json"
            )
        else:  # per_sample
            instruction_text = (
                "INSTRUCTIONS (Per-Sample Mode):\n"
                "1. Review plotted curves: Individual sample (Breakage + Cycle)\n"
                "2. E_init fit shown as dashed line with value in legend\n"
                "3. Statistics box shows E_init and R² for this sample\n"
                "4. Enter strain values for ROI boundaries in the text boxes\n"
                "5. Click 'Update ROI' to recalculate E_init and preview fit\n"
                "6. Click 'Save & Next ➜' to confirm and move to next sample\n"
                "7. E_init values saved automatically to sample_metadata.json"
            )
        
        self.fig.text(0.15, 0.02, instruction_text, fontsize=8.5, 
                     bbox=dict(boxstyle='round', facecolor='#F5F5DC', alpha=0.8, 
                              edgecolor='#8B7355', linewidth=1.5),
                     verticalalignment='bottom')
        
        # Plot first type or first sample
        if self.mode == "per_type":
            self.plot_type(self.sample_types[0])
        else:  # per_sample
            self.plot_type(self.sample_types[0], self.current_samples[0])
        
        # Show plot
        plt.show()
        
        return self.roi_config


def main():
    """Standalone execution"""
    parser = argparse.ArgumentParser(description='Interactive ROI Selector for E_init extraction')
    parser.add_argument('--data-folder', required=True, help='Path to data folder')
    parser.add_argument('--types', required=True, nargs='+', help='Sample types to process')
    parser.add_argument('--output', default='configs/roi_config.json', 
                       help='Output path for ROI config')
    parser.add_argument('--mode', default='per_type', choices=['per_type', 'per_sample'],
                       help='ROI selection mode: per_type (one ROI per type) or per_sample (individual ROI per sample)')
    
    args = parser.parse_args()
    
    selector = InteractiveROISelector(
        data_folder=args.data_folder,
        sample_types=args.types,
        output_path=args.output,
        mode=args.mode
    )
    
    roi_config = selector.run()
    
    print("\n✓ ROI selection complete!")
    return roi_config


if __name__ == '__main__':
    main()
