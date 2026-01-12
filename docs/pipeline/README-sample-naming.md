# Sample Naming Convention Guide

## Naming Formats

- **Standard (Breakage/Cycle/MultiCycles, metadata, etc.)**: `ABC-D_X-#N`
- **Impact tests (dynamic impact)**: `ABC-D_X-EJ-#N`

Where `EJ` is the impact energy token (number + `J`, in Joules), inserted between `X` and `#N`.

### Components

- **A**: Architecture prefix
- **B**: Number of fibers
- **C**: Optional subinfo (gradient, auxetic, variable gap)
- **D**: Optional repetitions (architected samples only)
- **X**: Gap value(s)
- **EJ**: *(Impact only)* Impact energy, in Joules (e.g., `8J`, `16J`)
- **N**: Sample number

---

## A: Architecture Prefix

| Code | Type | Description |
|------|------|-------------|
| `W` | Single Braided Unit Cell | Single unit cell with braided fibers |
| `L` | Single Lattice Unit Cell | Single unit cell with lattice structure (no gap) |
| `AW` | Architected Braided | Multiple unit cells arranged in architecture |
| `AL` | Architected Lattice | Multiple lattice cells arranged in architecture (no gap) |

---

## B: Number of Fibers

Simple integer representing the total number of fibers in the sample.

**Examples**: `6`, `9`, `12`

---

## C: Optional Subinfo (3 subtypes)

### 1. Gradient: `GZZ`
- **G**: Indicates gradient sample
- **ZZ**: Percentage of fiber radius change

**Example**: `G20` = 20% fiber radius change

### 2. Auxetic: `AUXNKRLL`
- **AUX**: Indicates diameter variable/auxetic sample
- **N**: Number before K
- **K**: Number of reductions
- **R**: Separator (always "R")
- **LL**: Percentage reduction per step

**Example**: `AUXN2R10` = 2 reductions of 10% each

### 3. Variable Gap: `VG`
- **VG**: Indicates variable gap sample
- Gap values specified in X component

---

## D: Repetitions (Architected samples only)

Format: `PxU`
- **P**: Number of units in X direction
- **U**: Number of units in Y direction

**Examples**: `2x2`, `3x3`, `4x2`

---

## X: Gap Value(s)

### For standard samples (no VG):
Single number representing the gap in the unit used (typically micrometers)

**Example**: `100` = 100 μm gap

### For variable gap samples (VG):
Sequence of numbers separated by `-` representing gap progression through sample height

**Example**: `75-125-75` = Gap changes from 75 → 125 → 75

### For lattice samples (L, AL):
No gap component (lattices have no gap by definition)

---

## N: Sample Number

Integer following `#` symbol

**Example**: `#1`, `#31`, `#41`

---

## Complete Examples

### Basic Samples

| Sample ID | Description |
|-----------|-------------|
| `W6_100-#1` | Single braided unit cell, 6 fibers, 100 gap, sample #1 |
| `L6-#2` | Single lattice unit cell, 6 fibers, no gap, sample #2 |
| `W9_150-#5` | Single braided unit cell, 9 fibers, 150 gap, sample #5 |

### Architected Samples

| Sample ID | Description |
|-----------|-------------|
| `AW12-2x2_150-#3` | Architected braided, 12 fibers, 2x2 repetitions, 150 gap, sample #3 |
| `AL9-3x3-#1` | Architected lattice, 9 fibers, 3x3 repetitions, no gap, sample #1 |

### Gradient Samples

| Sample ID | Description |
|-----------|-------------|
| `W6G20_100-#1` | Gradient braided, 6 fibers, 20% radius change, 100 gap, sample #1 |
| `AW9G15-2x2_125-#2` | Architected gradient braided, 9 fibers, 15% radius change, 2x2, 125 gap |

### Auxetic Samples

| Sample ID | Description |
|-----------|-------------|
| `AW6AUXN2R10-2x2_150-#1` | Architected auxetic braided, 6 fibers, 2 reductions of 10%, 2x2, 150 gap |
| `W12AUXN3R5_200-#4` | Auxetic braided unit cell, 12 fibers, 3 reductions of 5%, 200 gap |

### Variable Gap Samples

| Sample ID | Description |
|-----------|-------------|
| `W6VG_75-125-75-#1` | Variable gap braided, 6 fibers, gap changes 75→125→75, sample #1 |
| `AW9VG-2x2_100-150-100-#2` | Architected variable gap, 9 fibers, 2x2, gap 100→150→100 |

### Impact Tests (Energy Token)

| Sample ID | Description |
|-----------|-------------|
| `AW6-4x4_100-8J-#1` | Impact test of sample type `AW6-4x4_100` using 8 Joules, sample #1 |
| `AW6-4x4_100-16J-#1` | Impact test of sample type `AW6-4x4_100` using 16 Joules, sample #1 |

---

## Extracted Information

The naming parser automatically extracts:

| Information | Source |
|-------------|--------|
| `architecture_type` | From prefix (W/L = unit_cell, AW/AL = architected) |
| `fabrication_type` | From prefix (W/AW = braided, L/AL = lattice) |
| `num_fibers` | From B component |
| `fiber_gap` | From X component (null for lattices) |
| `repetitions` | From D component (architected only) |
| `gradient_percent` | From C component (if GZZ) |
| `auxetic_info` | From C component (if AUXNKRLL) |
| `variable_gap_sequence` | From X component (if VG) |

---

## Predefined Defaults

When generating sample metadata, the following defaults are used:

| Property | Default Value | Source |
|----------|---------------|--------|
| `material_name` | "Nitinol" | Predefined |
| `diameter` | 5.0 mm | Predefined |
| `fiber_radius` | 0.2 mm | Predefined |
| `height` | Variable | User-provided / case-dependent |
| `effective_modulus_initial` | Variable | User-provided / case-dependent |

---

## Testing the Parser

Run the parser test:

```bash
python -m metatextile_mechanalyzer.core.sample_name_parser
```

This will test all naming patterns and show parsed results.

---

## Integration with Analysis System

1. Phase 1 (`scripts/run_plotting.py`) reads `plot_config.json` and scans `data_folder/csvs/<TestType>/...`.
2. The naming parser extracts the sample type + sample number from filenames.
3. For Impact filenames with an energy token (e.g., `...-8J-#1`), the energy token is treated as test metadata while the underlying sample type remains the part before `-<E>J-#N`.
4. Phase 1 generates/updates `configs/<case>/sample_metadata.json`, `roi_config.json`, and `analysis_config.json`.
5. Phase 2 (`scripts/run_analysis.py`) consumes those config artifacts to compute mechanical metrics.

---

## Notes

- Sample names are case-sensitive
- Trailing `_ensayo1`, `_test1` etc. are automatically removed for backwards compatibility
- Only formats starting with `W`, `L`, `AW`, or `AL` are valid
- Samples with invalid naming format will be skipped with a warning
- Lattice samples (L, AL) never have gap values
- Variable gap samples must have `VG` in C component
- Repetitions (D component) only apply to architected samples (AW, AL)
