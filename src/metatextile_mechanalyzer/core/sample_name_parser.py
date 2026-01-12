#!/usr/bin/env python3
"""Sample naming convention parser for textile architected materials.

Core Naming Convention: ABC-D_X-#N
- A: Architecture type (W, L, AW, AL)
- B: Number of fibers
- C: Optional subinfo (GZZ, AUXKLL, VG)
- D: Optional repetitions for architected (PxU)
- X: Gap value(s)
- N: Sample number

Impact tests may include an additional energy token before the sample number:
    ABC-D_X-<E>J-#N

The parser ignores the optional "-<E>J" token so the base sample type (ABC-D_X)
still parses correctly.

Examples:
  W6_100-#1        -> Single braided unit cell, 6 fibers, 100 gap
  L6-#2            -> Single lattice unit cell, 6 fibers, no gap
  AW12-2x2_150-#3  -> Architected braided, 12 fibers, 2x2 repetitions, 150 gap
  AL9-3x3-#1       -> Architected lattice, 9 fibers, 3x3 repetitions, no gap
  W6G20_100-#1     -> Gradient braided, 6 fibers, 20% radius change, 100 gap
  AW6AUX2-10-2x2_150-#1 -> Auxetic braided, 6 fibers, 2 reductions of 10%, 2x2, 150 gap
  W6VG_75-125-75-#1 -> Variable gap braided, 6 fibers, gap changes 75->125->75
"""

import re
from dataclasses import dataclass
from typing import Optional, List, Tuple
from enum import Enum

from metatextile_mechanalyzer.core.sample_metadata import ArchitectureType, FabricationType


class ArchPrefix(Enum):
    """Architecture prefix types."""
    W = "W"    # Single braided unit cell
    L = "L"    # Single lattice unit cell
    AW = "AW"  # Architected braided
    AL = "AL"  # Architected lattice


@dataclass
class ParsedSampleName:
    """Parsed components from sample name."""
    # Raw components
    arch_prefix: str  # W, L, AW, AL
    num_fibers: int
    gradient_percent: Optional[int] = None  # GZZ
    auxetic_num_reductions: Optional[int] = None  # K in AUXNKRLL
    auxetic_reduction_percent: Optional[int] = None  # LL in AUXNKRLL
    variable_gap: bool = False  # VG
    repetitions_x: Optional[int] = None  # P in PxU
    repetitions_y: Optional[int] = None  # U in PxU
    gap_values: Optional[List[float]] = None  # X or gap sequence
    sample_number: Optional[int] = None  # N
    
    # Derived properties
    architecture_type: ArchitectureType = ArchitectureType.UNIT_CELL
    fabrication_type: FabricationType = FabricationType.BRAIDED
    is_architected: bool = False
    has_gap: bool = True
    
    def __post_init__(self):
        """Derive properties from parsed components."""
        # Determine if architected
        self.is_architected = self.arch_prefix in ['AW', 'AL']
        
        # Determine architecture type
        if self.is_architected:
            self.architecture_type = ArchitectureType.ARCHITECTED
        else:
            self.architecture_type = ArchitectureType.UNIT_CELL
        
        # Determine fabrication type
        if self.arch_prefix in ['L', 'AL']:
            self.fabrication_type = FabricationType.LATTICE
            self.has_gap = False
        else:
            self.fabrication_type = FabricationType.BRAIDED
            self.has_gap = True
    
    def get_gap_value(self) -> Optional[float]:
        """Get single gap value in mm (if not variable gap).
        
        Converts from micrometers to mm by multiplying by 0.001.
        """
        if self.gap_values and len(self.gap_values) == 1:
            return self.gap_values[0] * 0.001  # Convert from µm to mm
        return None
    
    def get_gap_description(self) -> str:
        """Get human-readable gap description in mm."""
        if not self.has_gap:
            return "No gap (lattice)"
        if self.variable_gap and self.gap_values:
            gap_vals_mm = [f"{v*0.001:.3f}" for v in self.gap_values]
            return f"Variable gap: {' -> '.join(gap_vals_mm)} mm"
        if self.gap_values:
            return f"{self.gap_values[0]*0.001:.3f} mm"
        return "Unknown"
    
    def get_notes(self) -> str:
        """Generate notes describing special features."""
        notes = []
        
        if self.gradient_percent is not None:
            notes.append(f"Gradient: {self.gradient_percent}% fiber radius change")
        
        if self.auxetic_num_reductions is not None:
            notes.append(f"Auxetic: {self.auxetic_num_reductions} reductions of {self.auxetic_reduction_percent}%")
        
        if self.variable_gap:
            notes.append(f"Variable gap: {self.get_gap_description()}")
        
        if self.repetitions_x and self.repetitions_y:
            notes.append(f"Repetitions: {self.repetitions_x}x{self.repetitions_y}")
        
        return "; ".join(notes) if notes else "Standard sample"


def parse_sample_name(sample_id: str) -> Optional[ParsedSampleName]:
    """Parse sample name according to naming convention.
    
    Args:
        sample_id: Sample identifier (e.g., "AW6-2x2_150-#3")
        
    Returns:
        ParsedSampleName object or None if parsing fails
    """
    # Remove trailing test identifiers (e.g., "_ensayo1")
    sample_id_clean = re.sub(r'_ensayo\d+$', '', sample_id)
    sample_id_clean = re.sub(r'_test\d*$', '', sample_id_clean)

    # Impact filenames may include an energy token (e.g., "-8J") before "-#N".
    # Strip it so the remaining ID matches the core naming convention.
    sample_id_clean = re.sub(r'-(\d+(?:\.\d+)?)J(?=-#)', '', sample_id_clean)

    # Extract sample number robustly (some regex matches may stop early since patterns are permissive).
    sample_number_hint = None
    m_num = re.search(r'-#(\d+)', sample_id_clean)
    if m_num:
        sample_number_hint = int(m_num.group(1))
    
    # Main pattern: ABC-D_X-#N
    # Where:
    #   A = AW|AL|W|L
    #   B = \d+
    #   C = (G\d+|AUXNKRLL|VG)?
    #   D = (\d+x\d+)?
    #   X = gap values
    #   N = sample number
    
    # Complex regex to capture all components
    # AUXNKRLL: AUX followed by N (number), K (number), R, LL (number)
    pattern = r'^(AW|AL|W|L)(\d+)(G\d+|AUXN\d+R\d+|VG)?(?:-(\d+x\d+))?_?([\d\-]+)?(?:-#(\d+))?'
    
    match = re.match(pattern, sample_id_clean)
    
    if not match:
        # Try simpler pattern for basic samples
        simple_pattern = r'^(AW|AL|W|L)(\d+)(?:-(\d+x\d+))?(?:_?([\d\-]+))?(?:-#(\d+))?'
        match = re.match(simple_pattern, sample_id_clean)
        
        if not match:
            return None
        
        # Unpack simple pattern
        arch_prefix = match.group(1)
        num_fibers = int(match.group(2))
        repetitions = match.group(3)
        gap_str = match.group(4)
        sample_num = match.group(5)
        
        subinfo = None
    else:
        # Unpack complex pattern
        arch_prefix = match.group(1)
        num_fibers = int(match.group(2))
        subinfo = match.group(3)
        repetitions = match.group(4)
        gap_str = match.group(5)
        sample_num = match.group(6)
    
    # Parse subinfo (C component)
    gradient_percent = None
    auxetic_num_reductions = None
    auxetic_reduction_percent = None
    variable_gap = False
    
    if subinfo:
        # Check for gradient GZZ
        g_match = re.match(r'G(\d+)', subinfo)
        if g_match:
            gradient_percent = int(g_match.group(1))
        
        # Check for auxetic AUXNKRLL (e.g., AUXN2R10 -> 2 reductions of 10%)
        aux_match = re.match(r'AUXN(\d+)R(\d+)', subinfo)
        if aux_match:
            auxetic_num_reductions = int(aux_match.group(1))
            auxetic_reduction_percent = int(aux_match.group(2))
        
        # Check for variable gap VG
        if subinfo == 'VG':
            variable_gap = True
    
    # Parse repetitions (D component)
    rep_x = None
    rep_y = None
    if repetitions:
        rep_match = re.match(r'(\d+)x(\d+)', repetitions)
        if rep_match:
            rep_x = int(rep_match.group(1))
            rep_y = int(rep_match.group(2))
    
    # Parse gap values (X component)
    gap_values = None
    if gap_str:
        if '-' in gap_str and (variable_gap or arch_prefix in ['W', 'AW']):
            # Variable gap: multiple values separated by -
            gap_values = [float(x) for x in gap_str.split('-') if x]  # Filter out empty strings
        else:
            # Single gap value
            try:
                gap_values = [float(gap_str)]
            except ValueError:
                pass  # Skip if cannot convert
    
    # Parse sample number
    sample_number = int(sample_num) if sample_num else sample_number_hint
    
    # Create parsed object
    parsed = ParsedSampleName(
        arch_prefix=arch_prefix,
        num_fibers=num_fibers,
        gradient_percent=gradient_percent,
        auxetic_num_reductions=auxetic_num_reductions,
        auxetic_reduction_percent=auxetic_reduction_percent,
        variable_gap=variable_gap,
        repetitions_x=rep_x,
        repetitions_y=rep_y,
        gap_values=gap_values,
        sample_number=sample_number
    )
    
    return parsed


def calculate_fiber_radius(base_radius: float = 0.2, 
                          gradient_percent: Optional[int] = None,
                          position: str = "average") -> float:
    """Calculate fiber radius considering gradient.
    
    Args:
        base_radius: Base fiber radius in mm
        gradient_percent: Gradient percentage change (if applicable)
        position: "start", "end", or "average" for gradient samples
        
    Returns:
        Fiber radius in mm
    """
    if gradient_percent is None:
        return base_radius
    
    if position == "average":
        return base_radius  # Average is the base
    elif position == "start":
        return base_radius * (1 - gradient_percent / 200)
    elif position == "end":
        return base_radius * (1 + gradient_percent / 200)
    else:
        return base_radius


def calculate_diameter_from_auxetic(base_diameter: float = 5.0,
                                    auxetic_num_reductions: Optional[int] = None,
                                    auxetic_reduction_percent: Optional[int] = None,
                                    position: str = "average") -> float:
    """Calculate diameter for auxetic samples.
    
    Args:
        base_diameter: Base diameter in mm
        auxetic_num_reductions: Number of reductions (K in AUXNKRLL)
        auxetic_reduction_percent: Percentage reduction per step (LL in AUXNKRLL)
        position: "minimum", "maximum", or "average"
        
    Returns:
        Diameter in mm
    """
    if auxetic_num_reductions is None or auxetic_reduction_percent is None:
        return base_diameter
    
    if position == "average":
        return base_diameter
    elif position == "minimum":
        # After all reductions
        reduction_factor = (1 - auxetic_reduction_percent / 100) ** auxetic_num_reductions
        return base_diameter * reduction_factor
    elif position == "maximum":
        return base_diameter
    else:
        return base_diameter


if __name__ == '__main__':
    # Test the parser
    test_samples = [
        "W6_100-#1",
        "L6-#2",
        "AW12-2x2_150-#3",
        "AL9-3x3-#1",
        "W6G20_100-#1",
        "AW6AUXN2R10-2x2_150-#1",
        "W6VG_75-125-75-#1",
    ]
    
    print("Sample Name Parser - Test Results")
    print("=" * 80)
    
    for sample_id in test_samples:
        print(f"\nSample: {sample_id}")
        parsed = parse_sample_name(sample_id)
        
        if parsed:
            print(f"  Architecture: {parsed.architecture_type.value} ({parsed.arch_prefix})")
            print(f"  Fabrication: {parsed.fabrication_type.value}")
            print(f"  Fibers: {parsed.num_fibers}")
            if parsed.repetitions_x:
                print(f"  Repetitions: {parsed.repetitions_x}x{parsed.repetitions_y}")
            if parsed.has_gap:
                print(f"  Gap: {parsed.get_gap_description()}")
            else:
                print(f"  Gap: None (lattice)")
            if parsed.gradient_percent:
                print(f"  Gradient: {parsed.gradient_percent}%")
            if parsed.auxetic_num_reductions:
                print(f"  Auxetic: {parsed.auxetic_num_reductions} reductions of {parsed.auxetic_reduction_percent}%")
            print(f"  Notes: {parsed.get_notes()}")
        else:
            print("  ⚠ Failed to parse")
    
    print("\n" + "=" * 80)
