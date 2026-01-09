"""
ROI Configuration Generator and Manager

Handles creation, loading, and saving of ROI (Region of Interest) configurations
for E_init extraction from mechanical test data.

Each sample type has specific strain regions where E_init should be extracted.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
import json
from datetime import datetime


@dataclass
class ROIDefinition:
    """ROI definition for a single sample type"""
    em_start: float  # Strain where E_init extraction starts
    em_end: float    # Strain where E_init extraction ends
    samples_included: List[str] = field(default_factory=list)
    notes: str = ""
    verified: bool = False  # User has verified this ROI
    
    def __post_init__(self):
        """Validate ROI"""
        if self.em_start >= self.em_end:
            raise ValueError(f"em_start ({self.em_start}) must be < em_end ({self.em_end})")
        if self.em_start < 0 or self.em_end < 0:
            raise ValueError(f"Strain values must be positive")
        if self.em_end > 1.0:
            raise ValueError(f"Strain values should be in decimal form (0-1), got {self.em_end}")
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)


@dataclass  
class ROIConfig:
    """Complete ROI configuration for a project"""
    project_name: str
    generated_from: str
    types: Dict[str, ROIDefinition] = field(default_factory=dict)
    description: str = "ROI definitions for E_init extraction"
    date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    
    def add_type(self, type_name: str, em_start: float, em_end: float,
                 samples: Optional[List[str]] = None, notes: str = "",
                 verified: bool = False):
        """
        Add ROI definition for a type
        
        Args:
            type_name: Sample type (e.g., 'AL6-4x4')
            em_start: Start strain for E_init extraction
            em_end: End strain for E_init extraction
            samples: List of sample IDs of this type
            notes: Optional notes about this ROI
            verified: Whether user has verified this ROI
        """
        roi = ROIDefinition(
            em_start=em_start,
            em_end=em_end,
            samples_included=samples or [],
            notes=notes,
            verified=verified
        )
        self.types[type_name] = roi
    
    def get_roi(self, type_name: str) -> Optional[ROIDefinition]:
        """Get ROI definition for a type"""
        return self.types.get(type_name)
    
    def get_strain_range(self, type_name: str) -> Optional[Tuple[float, float]]:
        """Get (em_start, em_end) tuple for a type"""
        roi = self.get_roi(type_name)
        if roi:
            return (roi.em_start, roi.em_end)
        return None
    
    def update_roi(self, type_name: str, em_start: float, em_end: float, verified: bool = True):
        """Update ROI bounds for a type"""
        if type_name in self.types:
            self.types[type_name].em_start = em_start
            self.types[type_name].em_end = em_end
            self.types[type_name].verified = verified
        else:
            self.add_type(type_name, em_start, em_end, verified=verified)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'metadata': {
                'project_name': self.project_name,
                'generated_from': self.generated_from,
                'description': self.description,
                'date': self.date
            },
            'types': {
                type_name: roi.to_dict()
                for type_name, roi in self.types.items()
            }
        }
    
    def save(self, output_path: Path):
        """
        Save ROI config to JSON file
        
        Args:
            output_path: Path to output JSON file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        print(f"✓ ROI config saved to: {output_path}")
    
    @classmethod
    def load(cls, config_path: Path) -> 'ROIConfig':
        """
        Load ROI config from JSON file
        
        Args:
            config_path: Path to JSON file
            
        Returns:
            ROIConfig object
        """
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"ROI config not found: {config_path}")
        
        with open(config_path, 'r') as f:
            data = json.load(f)
        
        metadata = data.get('metadata', {})
        types_data = data.get('types', {})
        
        # Create ROIConfig
        config = cls(
            project_name=metadata.get('project_name', 'Unknown'),
            generated_from=metadata.get('generated_from', 'Unknown'),
            description=metadata.get('description', ''),
            date=metadata.get('date', datetime.now().strftime("%Y-%m-%d"))
        )
        
        # Add type definitions
        for type_name, roi_data in types_data.items():
            roi = ROIDefinition(
                em_start=roi_data['em_start'],
                em_end=roi_data['em_end'],
                samples_included=roi_data.get('samples_included', []),
                notes=roi_data.get('notes', ''),
                verified=roi_data.get('verified', False)
            )
            config.types[type_name] = roi
        
        return config
    
    @classmethod
    def create_default(cls, project_name: str, type_names: List[str],
                       generated_from: str = "default") -> 'ROIConfig':
        """
        Create default ROI config with placeholder values
        
        Args:
            project_name: Name of project
            type_names: List of sample type names
            generated_from: Source (e.g., plot config filename)
            
        Returns:
            ROIConfig with default values (0.01-0.03 strain)
        """
        config = cls(
            project_name=project_name,
            generated_from=generated_from
        )
        
        # Add default ROI for each type
        for type_name in type_names:
            config.add_type(
                type_name=type_name,
                em_start=0.01,  # Default: 1% strain
                em_end=0.03,    # Default: 3% strain
                notes="Default ROI - please verify with interactive selector",
                verified=False
            )
        
        return config
    
    def print_summary(self):
        """Print summary of ROI configuration"""
        print("\n" + "="*60)
        print("ROI CONFIGURATION SUMMARY")
        print("="*60)
        print(f"\nProject: {self.project_name}")
        print(f"Generated from: {self.generated_from}")
        print(f"Date: {self.date}")
        print(f"\nTotal types: {len(self.types)}")
        
        for type_name, roi in sorted(self.types.items()):
            status = "✓" if roi.verified else "○"
            print(f"\n{status} {type_name}:")
            print(f"    ROI: [{roi.em_start:.4f} - {roi.em_end:.4f}] strain")
            print(f"    Samples: {len(roi.samples_included)}")
            if roi.notes:
                print(f"    Notes: {roi.notes}")


def create_roi_template(output_path: Path, type_names: List[str],
                       project_name: str = "MyProject"):
    """
    Create a template ROI config file
    
    Args:
        output_path: Where to save template
        type_names: List of sample types
        project_name: Project name
    """
    config = ROIConfig.create_default(project_name, type_names)
    config.save(output_path)
    
    print(f"\nTemplate created with default ROI values.")
    print(f"Use interactive ROI selector to adjust values.")


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\nROI Config Generator")
        print("="*40)
        print("\nUsage:")
        print("  python roi_config_generator.py create <output_path> <type1> <type2> ...")
        print("  python roi_config_generator.py load <config_path>")
        print("\nExamples:")
        print("  python roi_config_generator.py create configs/test_roi.json AL6-4x4 W6_100")
        print("  python roi_config_generator.py load configs/test_roi.json")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "create":
        if len(sys.argv) < 4:
            print("Error: Provide output path and at least one type name")
            sys.exit(1)
        
        output_path = Path(sys.argv[2])
        type_names = sys.argv[3:]
        
        create_roi_template(output_path, type_names)
        
        # Load and print
        config = ROIConfig.load(output_path)
        config.print_summary()
    
    elif command == "load":
        if len(sys.argv) < 3:
            print("Error: Provide config path")
            sys.exit(1)
        
        config_path = Path(sys.argv[2])
        config = ROIConfig.load(config_path)
        config.print_summary()
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)
