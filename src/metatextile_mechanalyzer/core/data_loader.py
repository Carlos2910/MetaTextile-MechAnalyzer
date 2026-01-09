"""
Data Loader Module

Robust CSV loading from parent folder structure.
Handles different CSV formats and automatically extracts metadata from filenames.

Expected folder structure:
    data/<case>/output/csvs/
        ├── Breakage/*.csv
        ├── Cycle/*.csv
        └── MultiCycles/*.csv
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from metatextile_mechanalyzer.core.sample_name_parser import parse_sample_name

@dataclass
class TestData:
    """Container for single test data"""
    sample_id: str
    type: str
    test_type: str  # 'Breakage', 'Cycle', 'MultiCycles'
    file_path: Path
    
    # Main data arrays
    strain: np.ndarray
    stress: np.ndarray
    load: np.ndarray
    time: Optional[np.ndarray] = None
    
    # Metadata
    height: Optional[float] = None  # mm, extracted from data or column name
    diameter: Optional[float] = 5.0  # mm, default
    
    # Sample properties from naming
    architecture_type: Optional[str] = None
    fabrication_type: Optional[str] = None
    num_fibers: Optional[int] = None
    fiber_radius: Optional[float] = None
    fiber_gap: Optional[float] = None
    
    # Additional metadata
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate data after initialization"""
        if len(self.strain) != len(self.stress):
            raise ValueError(f"Strain and stress arrays must have same length")
        if len(self.strain) != len(self.load):
            raise ValueError(f"Strain and load arrays must have same length")


class DataLoader:
    """
    Load test data from parent folder structure
    """
    
    def __init__(self, parent_folder: Path, column_mapping: Optional[Dict[str, str]] = None):
        """
        Initialize data loader
        
        Args:
            parent_folder: Path to parent folder (e.g., 'data/case-1/output/')
            column_mapping: Optional dict mapping standard names to actual column names
                           e.g., {'strain': 'Engineering Strain', 'stress': 'Engineering Stress (MPa)'}
        """
        self.parent_folder = Path(parent_folder)
        self.column_mapping = column_mapping or self._default_column_mapping()
        
        # Storage for loaded data
        self.data_by_type: Dict[str, Dict[str, List[TestData]]] = {}
        self.all_types: List[str] = []
        
    @staticmethod
    def _default_column_mapping() -> Dict[str, str]:
        """Default column name mapping"""
        return {
            'strain': 'Engineering Strain',
            'stress': 'Engineering Stress (MPa)',
            'load': 'Load (N)',
            'time': 'Time (s)'
        }
    
    def scan_folder_structure(self) -> Dict[str, List[Path]]:
        """
        Scan parent folder for Type/TestType/*.csv structure
        
        Returns:
            Dict mapping (Type, TestType) -> List[Path]
        """
        structure = {}
        
        if not self.parent_folder.exists():
            raise FileNotFoundError(f"Parent folder not found: {self.parent_folder}")
        
        # Find all type folders
        for type_folder in self.parent_folder.iterdir():
            if not type_folder.is_dir():
                continue
            
            type_name = type_folder.name
            
            # Skip output/results folders
            if type_name.startswith('results_') or type_name == 'output':
                continue
            
            # Find test type folders
            for test_folder in type_folder.iterdir():
                if not test_folder.is_dir():
                    continue
                
                test_type = test_folder.name
                if test_type not in ['Breakage', 'Cycle', 'MultiCycles']:
                    continue
                
                # Find CSV files
                csv_files = list(test_folder.glob('*.csv'))
                if csv_files:
                    key = (type_name, test_type)
                    structure[key] = csv_files
        
        return structure
    
    def load_csv_file(self, file_path: Path, type_name: str, test_type: str) -> Optional[TestData]:
        """
        Load single CSV file into TestData object
        
        Args:
            file_path: Path to CSV file
            type_name: Sample type (e.g., 'AL6-4x4')
            test_type: Test type ('Breakage', 'Cycle', 'MultiCycles')
            
        Returns:
            TestData object or None if loading fails
        """
        try:
            # Read CSV
            df = pd.read_csv(file_path)
            
            # Extract sample ID from filename
            sample_id = file_path.stem  # Filename without extension
            
            # Find columns
            strain_col = self._find_column(df, ['strain', 'engineering strain', 'nominal strain'])
            stress_col = self._find_column(df, ['stress', 'engineering stress', 'nominal stress', 'mpa'])
            load_col = self._find_column(df, ['load', 'force'])
            time_col = self._find_column(df, ['time'], required=False)
            
            if not all([strain_col, stress_col, load_col]):
                print(f"Warning: Missing required columns in {file_path.name}")
                return None
            
            # Extract data
            strain = df[strain_col].values
            stress = df[stress_col].values
            load = df[load_col].values
            time = df[time_col].values if time_col else None
            
            # Remove NaN values
            valid_mask = ~(np.isnan(strain) | np.isnan(stress) | np.isnan(load))
            strain = strain[valid_mask]
            stress = stress[valid_mask]
            load = load[valid_mask]
            if time is not None:
                time = time[valid_mask]
            
            # Extract height from column name or data
            height = self._extract_height(df, load)
            
            # Parse sample name for metadata
            parsed_name = parse_sample_name(sample_id)
            
            # Create TestData object
            test_data = TestData(
                sample_id=sample_id,
                type=type_name,
                test_type=test_type,
                file_path=file_path,
                strain=strain,
                stress=stress,
                load=load,
                time=time,
                height=height,
                architecture_type=parsed_name.get('architecture_type'),
                fabrication_type=parsed_name.get('fabrication_type'),
                num_fibers=parsed_name.get('num_fibers'),
                fiber_radius=parsed_name.get('fiber_radius'),
                fiber_gap=parsed_name.get('fiber_gap'),
                metadata={'parsed_name': parsed_name}
            )
            
            return test_data
            
        except Exception as e:
            print(f"Error loading {file_path.name}: {e}")
            return None
    
    def _find_column(self, df: pd.DataFrame, possible_names: List[str], required: bool = True) -> Optional[str]:
        """
        Find column in dataframe by trying multiple possible names (case-insensitive)
        
        Args:
            df: DataFrame
            possible_names: List of possible column names
            required: If True, raise error if not found
            
        Returns:
            Actual column name or None
        """
        df_columns_lower = {col.lower(): col for col in df.columns}
        
        for name in possible_names:
            if name.lower() in df_columns_lower:
                return df_columns_lower[name.lower()]
        
        if required:
            raise ValueError(f"Could not find column matching any of: {possible_names}")
        return None
    
    def _extract_height(self, df: pd.DataFrame, load: np.ndarray) -> Optional[float]:
        """
        Extract sample height from column names or data
        
        Priority:
        1. Column name containing 'height' and 'distance'
        2. Deduce from initial load and stress (requires area)
        
        Args:
            df: DataFrame
            load: Load array
            
        Returns:
            Height in mm or None
        """
        # Method 1: Look for height in column names
        for col in df.columns:
            col_lower = col.lower()
            if 'height' in col_lower or ('distance' in col_lower and 'plate' in col_lower):
                # Try to extract numeric value from column name
                import re
                numbers = re.findall(r'\d+\.?\d*', col)
                if numbers:
                    return float(numbers[0])
        
        # Method 2: Could not determine height
        return None
    
    def load_all_data(self) -> Dict[str, Dict[str, List[TestData]]]:
        """
        Load all CSV files from parent folder
        
        Returns:
            Dict: {type_name: {test_type: [TestData objects]}}
        """
        structure = self.scan_folder_structure()
        
        self.data_by_type = {}
        self.all_types = []
        
        for (type_name, test_type), csv_files in structure.items():
            if type_name not in self.data_by_type:
                self.data_by_type[type_name] = {}
                self.all_types.append(type_name)
            
            if test_type not in self.data_by_type[type_name]:
                self.data_by_type[type_name][test_type] = []
            
            for csv_file in csv_files:
                test_data = self.load_csv_file(csv_file, type_name, test_type)
                if test_data:
                    self.data_by_type[type_name][test_type].append(test_data)
        
        return self.data_by_type
    
    def get_types(self) -> List[str]:
        """Get list of all sample types"""
        return self.all_types
    
    def get_test_data(self, type_name: str, test_type: Optional[str] = None) -> List[TestData]:
        """
        Get test data for specific type and optionally test type
        
        Args:
            type_name: Sample type (e.g., 'AL6-4x4')
            test_type: Optional test type filter ('Breakage', 'Cycle', 'MultiCycles')
            
        Returns:
            List of TestData objects
        """
        if type_name not in self.data_by_type:
            return []
        
        if test_type:
            return self.data_by_type[type_name].get(test_type, [])
        else:
            # Return all test types for this type
            all_data = []
            for test_list in self.data_by_type[type_name].values():
                all_data.extend(test_list)
            return all_data
    
    def print_summary(self):
        """Print summary of loaded data"""
        print("\n" + "="*60)
        print("DATA LOADER SUMMARY")
        print("="*60)
        print(f"\nParent folder: {self.parent_folder}")
        print(f"Total types: {len(self.all_types)}")
        
        for type_name in sorted(self.all_types):
            print(f"\n{type_name}:")
            for test_type in ['Breakage', 'Cycle', 'MultiCycles']:
                data_list = self.data_by_type[type_name].get(test_type, [])
                if data_list:
                    print(f"  {test_type}: {len(data_list)} samples")
                    for data in data_list:
                        print(f"    - {data.sample_id} ({len(data.strain)} points)")


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python data_loader.py <parent_folder>")
        sys.exit(1)
    
    parent_folder = Path(sys.argv[1])
    
    loader = DataLoader(parent_folder)
    loader.load_all_data()
    loader.print_summary()
