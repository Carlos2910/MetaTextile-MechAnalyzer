# Pre-Data Treatment Folder

This folder contains tools for the initial phase (Phase 0) of data pre-treatment for textile testing data. The main interactive Jupyter notebook `main_pre_data_treatment_analysis.ipynb` allows users to manually preprocess raw test data from Breakage, Cycle, and MultiCycles tests, handling noise and preparing data for further analysis.

Impact tests are handled by the Phase 1 pipeline (automatic cleaning + plotting) rather than the Phase 0 notebook workflow.

## Overview

The pre-data treatment process is designed to clean and normalize raw mechanical testing data from CSV files. Test data may contain noise, especially around regions where extensometers are extracted or during cyclic loading. The utilities in `utils.py` provide methods to filter noise, detect and remove problematic regions, and shift data to appropriate coordinate systems.

## Files

- `main_pre_data_treatment_analysis.ipynb`: Interactive Jupyter notebook for step-by-step data preprocessing
- `utils.py`: Core utility functions for data processing
- `utils_images.py`: Image and plotting utilities
- `__init__.py`: Package initialization

## How to Use `main_pre_data_treatment_analysis.ipynb`

### Prerequisites

- Jupyter Notebook environment
- Required Python packages: numpy, pandas, matplotlib, scipy, scikit-learn
- Raw test data in CSV format located in the `Data/` folder

### Step-by-Step Usage

1. **Open the Notebook**: Launch `main_pre_data_treatment_analysis.ipynb` in Jupyter.

2. **Import Libraries**: Run the first code cell to import necessary modules from `utils.py`.

3. **Set Base Folder**: 
   - Modify the `sample_folder` variable to point to your specific sample directory (e.g., `'Data/Architected-Paper/AS6G25-4x4_100'`).
   - This should contain subfolders for different test types (Breakage, Cycle, MultiCycles).

4. **Define Test Type**:
   - Uncomment one of the test type assignments:
     - `test_type="Breakage"` for breakage tests
     - `test_type="Cycle"` for single cycle tests  
     - `test_type="MultiCycles"` for multi-cycle tests

5. **Set Testing Mode**:
   - Set `testing = True` for dry-run mode (no files saved)
   - Set `testing = False` to save processed data and plots

6. **Configure Test Parameters**:
   - Adjust physical parameters: `radius`, `fiberRadius`, `gap`, `equivalent_area`, `lateral`
   - Set noise region boundaries: `start`, `end` (indices for noise deletion)
   - Define extensometer regions: `em_start`, `em_end` (arrays of start/end points)
   - Set filtering thresholds: `threshold_breakage`, `threshold_cycles`

7. **Select Sample File**:
   - Modify `ii` to select which CSV file to process from the sorted list
   - The notebook will display available files and process the selected one

8. **Run Processing**:
   - Execute the main processing cell to apply the appropriate treatment:
     - **Breakage**: Filters noise, deletes specified regions, shifts to (0,0)
     - **Cycle**: Processes upload/download phases of a single cycle
     - **MultiCycles**: Handles multiple loading cycles with recovery analysis

9. **Review Results**:
   - Check printed results and generated plots
   - Processed data includes normalized force, displacement, and strain columns

10. **Save Outputs** (if `testing = False`):
    - Configuration parameters saved to `config_test_data.json`
    - Processed CSV files saved to output folders
    - Plots saved as images

### Data Processing Methods

The notebook uses functions from `utils.py`:

- **ProcessDataBreakage**: For breakage tests - applies Savitzky-Golay filtering, removes noise regions, shifts coordinates
- **ProcessDataSingleCycle**: For cycle tests - processes loading and unloading phases separately
- **ProcessDataMultiCycles**: For multi-cycle tests - handles sequential cycles with recovery calculations

### Handling Noise

Test data often contains noise from:
- Extensometer extraction regions
- Mechanical vibrations during testing
- Sensor inaccuracies

The processing pipeline addresses this through:
- Savitzky-Golay smoothing filters
- Manual noise region deletion based on displacement indices
- Threshold-based data cleaning
- Coordinate system normalization

### Output Structure

When `testing = False`, outputs are saved to:
- `output-breakage/` folder in the parent directory
- Subfolders for images and processed CSVs
- JSON configuration files for reproducibility

### Tips

- Start with `testing = True` to preview results without saving
- Adjust `start` and `end` parameters based on visual inspection of raw data plots
- Use the generated plots to verify noise removal and data integrity
- Process one sample at a time for interactive parameter tuning