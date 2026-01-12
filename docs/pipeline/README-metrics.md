# Comprehensive Metrics Report
## Textile Metamaterial Mechanical Characterization

*Generated: December 20, 2025*

---

## Table of Contents

1. [Overview](#overview)
2. [Stiffness Metrics](#stiffness-metrics)
3. [Energy and Recovery Metrics](#energy-and-recovery-metrics)
4. [Friction Metrics](#friction-metrics)
5. [Multicycle Analysis Metrics](#multicycle-analysis-metrics)
6. [Derived Properties](#derived-properties)
7. [Impact Metrics](#impact-metrics)
8. [Summary](#summary)

---

## Overview

This report documents all mechanical metrics extracted from textile metamaterial testing. Metrics are organized by analysis category and stored in `sample_metadata.json` under specific properties.

### Sample Types Analyzed
- **W6_100**: Woven 6mm fiber, 100% density
- **AW6-2x2_100**: Auxetic Woven 6mm, 2x2 pattern, 100% density
- **AW6-3x3_100**: Auxetic Woven 6mm, 3x3 pattern, 100% density
- **AW6-4x4_100**: Auxetic Woven 6mm, 4x4 pattern, 100% density
- **AL6-4x4**: Auxetic Lattice 6mm, 4x4 pattern

### Test Types
- **Breakage**: Compression to failure (energy absorption)
- **Cycle**: Single load-unload cycle (recovery behavior)
- **MultiCycles**: Multiple consecutive cycles (degradation, damping)
- **Impact**: Impulsive loading (energy dissipation, force/efficiency, kinematics/rebound)

---

## Stiffness Metrics

**Source**: `analysis/stiffness/modulus_variation_analysis.py`  
**Stored in**: `sample_metadata.json` → `modulus_features`  
**Total metrics**: ~20 features

### Elastic Modulus Metrics

#### Yield Point Characteristics
| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `yield_strain` | % | Strain at yield point (end of elastic region) | ✓ |
| `yield_stress` | MPa | Stress at yield point | ✓ |
| `yield_modulus` | MPa | Tangent modulus at yield point | ✓ |

#### Plateau Region Characteristics
| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `plateau_start_strain` | % | Strain at plateau region start | ✓ |
| `plateau_end_strain` | % | Strain at plateau region end | ✓ |
| `plateau_modulus` | MPa | Average modulus in plateau region | ✓ |

#### Densification Characteristics
| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `densification_calc_strain` | % | Calculated densification onset strain | ✓ |
| `densification_modulus` | MPa | Modulus at densification onset | ✓ |

#### Jamming Point
| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `jamming_strain` | % | Strain at jamming transition | ✓ |

#### Global Metrics
| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `max_strain` | % | Maximum strain achieved | ✓ |

### Additional Stiffness Properties

**Source**: Ashby Analysis (`analysis/stiffness/ashby_analysis.py`)  
**Stored in**: Top-level `sample_metadata.json` properties

| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `effective_modulus` | MPa | Effective elastic modulus (initial linear region) | ✓ |
| `effective_modulus_strain` | % | Strain range used for effective modulus calculation | - |
| `ultimate_strength` | MPa | Maximum stress before failure | ✓ |
| `safe_operating_range` | % | Safe strain range (jamming - yield) | - |
| `stiffness_contrast_ratio` | - | Ratio of densification to plateau modulus | - |

---

## Energy and Recovery Metrics

**Source**: `analysis/energy_and_recovery/absorption_analysis.py`  
**Stored in**: `sample_metadata.json` → `energy_and_recovery_features`  
**Total metrics**: ~144 features (6 metrics × 2 types × 12 data points each)

### Metric Categories

Energy metrics are calculated for:
1. **3 base metrics**: SEA (Specific Energy Absorption), energy_density (Volumetric Energy Density), efficiency (Energy Absorption Efficiency)
2. **2 data types**: full (complete curve), sampled (smoothed for plotting)
3. **2 evaluation methods**: percent intervals (20%, 40%, 60%, 80%, 100% of max strain), key strains (yield, jamming, total)

### Data Structure

Each metric is stored as arrays containing values at specific evaluation points:

#### Percent Interval Arrays (5 points each)
| Array Name | Description | Points |
|------------|-------------|--------|
| `strain_{metric}_{type}_percent` | Strain values at percentage intervals | [20%, 40%, 60%, 80%, 100%] |
| `{metric}_{type}_percent` | Metric values at percentage intervals | [20%, 40%, 60%, 80%, 100%] |
| `{metric}_{type}_percent_std` | Standard deviations at percentage intervals | [20%, 40%, 60%, 80%, 100%] |

#### Key Strain Arrays (3 points each)
| Array Name | Description | Points |
|------------|-------------|--------|
| `strain_{metric}_{type}_key` | Strain values at key points | [yield, jamming, total] |
| `{metric}_{type}_key` | Metric values at key points | [yield, jamming, total] |
| `{metric}_{type}_key_std` | Standard deviations at key points | [yield, jamming, total] |

### 1. Specific Energy Absorption (SEA)

**Units**: kJ/kg (energy per unit mass)  
**Full curve**: `SEA_full_*` arrays  
**Sampled curve**: `SEA_sampled_*` arrays

### 2. Volumetric Energy Density (ED)

**Units**: kJ/m³ (energy per unit volume)  
**Full curve**: `energy_density_full_*` arrays  
**Sampled curve**: `energy_density_sampled_*` arrays

### 3. Energy Absorption Efficiency (η)

**Units**: % (ratio of actual energy to ideal rectangular energy)  
**Full curve**: `efficiency_full_*` arrays  
**Sampled curve**: `efficiency_sampled_*` arrays

### Complete Metric List

For each combination of **metric × type × evaluation method**, 3 arrays are created:

**SEA Metrics (24 arrays)**:
- `strain_SEA_full_percent`, `SEA_full_percent`, `SEA_full_percent_std`
- `strain_SEA_full_key`, `SEA_full_key`, `SEA_full_key_std`
- `strain_SEA_sampled_percent`, `SEA_sampled_percent`, `SEA_sampled_percent_std`
- `strain_SEA_sampled_key`, `SEA_sampled_key`, `SEA_sampled_key_std`

**Energy Density Metrics (24 arrays)**:
- `strain_energy_density_full_percent`, `energy_density_full_percent`, `energy_density_full_percent_std`
- `strain_energy_density_full_key`, `energy_density_full_key`, `energy_density_full_key_std`
- `strain_energy_density_sampled_percent`, `energy_density_sampled_percent`, `energy_density_sampled_percent_std`
- `strain_energy_density_sampled_key`, `energy_density_sampled_key`, `energy_density_sampled_key_std`

**Efficiency Metrics (24 arrays)**:
- `strain_efficiency_full_percent`, `efficiency_full_percent`, `efficiency_full_percent_std`
- `strain_efficiency_full_key`, `efficiency_full_key`, `efficiency_full_key_std`
- `strain_efficiency_sampled_percent`, `efficiency_sampled_percent`, `efficiency_sampled_percent_std`
- `strain_efficiency_sampled_key`, `efficiency_sampled_key`, `efficiency_sampled_key_std`

### Example Data Structure

```json
{
  "energy_and_recovery_features": {
    "AL6-4x4": {
      "SEA_full_percent": [1.2, 2.4, 3.6, 4.8, 6.0],
      "SEA_full_percent_std": [0.1, 0.15, 0.2, 0.25, 0.3],
      "strain_SEA_full_percent": [0.2, 0.4, 0.6, 0.8, 1.0],
      "SEA_full_key": [0.8, 3.2, 6.0],
      "SEA_full_key_std": [0.05, 0.18, 0.3],
      "strain_SEA_full_key": [0.15, 0.45, 1.0],
      "energy_density_full_percent": [2.4, 4.8, 7.2, 9.6, 12.0],
      "efficiency_full_percent": [45.2, 52.1, 58.9, 63.4, 65.8],
      ...
    }
  }
}
```

### Array Indexing

**Percent arrays** (index 0-4):
- `array[0]`: 20% of max strain
- `array[1]`: 40% of max strain  
- `array[2]`: 60% of max strain
- `array[3]`: 80% of max strain
- `array[4]`: 100% of max strain

**Key arrays** (index 0-2):
- `array[0]`: At yield strain
- `array[1]`: At jamming strain
- `array[2]`: At total/max strain

---

## Friction Metrics

**Source**: `analysis/friction/friction_analysis.py`  
**Stored in**: 
- `sample_metadata.json` → `friction_features` (5 derived metrics)
- JSON results file → `all_metrics` (16 total metrics)  
**Total metrics**: 16 metrics per sample type  
**Dependencies**: Multicycle analysis results + stiffness analysis + geometric properties

### Geometric Contact Metrics

| Metric | Unit | Description | Storage | Has Std |
|--------|------|-------------|---------|---------|
| `cs` | - | Contact sites (geometric calculation) | Both | No |
| `cs_density` | mm⁻³ | Contact site density (cs per unit volume) | Both | No |

**Contact Sites Formula**:
```
cs = (cells_x × cells_y × fibers²) + (2 × cells_x × cells_y - cells_x - cells_y) × 4 × fibers
```

### Frictional Synergy Metrics

| Metric | Unit | Description | Storage | Has Std |
|--------|------|-------------|---------|---------|
| `psi_firstCycle` | J/contacts | Frictional synergy (first cycle dissipation per contact) | Both | No |
| `psi_lastCycle` | J/contacts | Frictional synergy (last cycle dissipation per contact) | Both | No |

**Frictional Synergy Formula**:
```
ψ = ED_dissipation_per_cycle / cs
```

### Topological Locking Efficiency

| Metric | Unit | Description | Storage | Has Std |
|--------|------|-------------|---------|---------|
| `lambda_value` | - | Topological locking efficiency (cooperative gain per contact density) | Both | No |

**Topological Locking Efficiency Formula**:
```
λ = cooperative_gain_factor / cs_density
```

### Raw Stiffness Metrics (Referenced)

| Metric | Unit | Description | Storage | Source |
|--------|------|-------------|---------|--------|
| `stiffness_contrast_ratio` | - | Ratio of densification to plateau modulus | JSON only | Stiffness analysis |
| `cooperative_gain_factor` | - | Normalized load-bearing efficiency | JSON only | Stiffness analysis |
| `yield_stress` | MPa | Stress at yield point | JSON only | Stiffness analysis |
| `plateau_modulus` | MPa | Average modulus in plateau region | JSON only | Stiffness analysis |

### Raw Multicycle Metrics (Referenced)

| Metric | Unit | Description | Storage | Source |
|--------|------|-------------|---------|--------|
| `SEA_dissipation_firstCycle` | kJ/kg | Specific energy absorption (first cycle) | JSON only | Multicycle analysis |
| `SEA_dissipation_lastCycle` | kJ/kg | Specific energy absorption (last cycle) | JSON only | Multicycle analysis |
| `ED_dissipation_firstCycle` | kJ/m³ | Energy density dissipation (first cycle) | JSON only | Multicycle analysis |
| `ED_dissipation_lastCycle` | kJ/m³ | Energy density dissipation (last cycle) | JSON only | Multicycle analysis |
| `sdc_firstCycle` | % | Specific damping capacity (first cycle) | JSON only | Multicycle analysis |
| `sdc_lastCycle` | % | Specific damping capacity (last cycle) | JSON only | Multicycle analysis |

### Dependencies and Data Flow

Friction metrics depend on:
- **Multicycle analysis**: `SEA_dissipation_per_cycle`, `ED_dissipation_per_cycle`, `sdc_per_cycle`
- **Stiffness analysis**: `cooperative_gain_factor`, `stiffness_contrast_ratio`, `yield_stress`, `plateau_modulus`
- **Geometric properties**: `unit_cells_x`, `unit_cells_y`, `num_fibers`, `volume`

### Storage Strategy

- **sample_metadata.json**: Only derived friction metrics (`friction_features`)
- **JSON results file**: All metrics including referenced raw values for analysis traceability

### Example Data Structure

**sample_metadata.json**:
```json
{
  "friction_features": {
    "AL6-4x4": {
      "cs": 128,
      "cs_density": 0.034,
      "psi_firstCycle": 1.23,
      "psi_lastCycle": 1.15,
      "lambda_value": 2.45
    }
  }
}
```

**JSON results file** (`all_metrics`):
```json
{
  "cs": [128, 96, 64],
  "cs_density": [0.034, 0.028, 0.022],
  "psi_firstCycle": [1.23, 1.45, 1.67],
  "psi_lastCycle": [1.15, 1.32, 1.58],
  "lambda_values": [2.45, 2.12, 1.89],
  "stiffness_contrast_ratio": [3.2, 2.8, 2.5],
  "cooperative_gain_factor": [1.8, 1.6, 1.4],
  "yield_stress": [45.2, 38.1, 32.5],
  "plateau_modulus": [12.3, 10.8, 9.2],
  "SEA_dissipation_firstCycle": [2.1, 1.9, 1.7],
  "SEA_dissipation_lastCycle": [1.8, 1.6, 1.4],
  "ED_dissipation_firstCycle": [0.45, 0.38, 0.32],
  "ED_dissipation_lastCycle": [0.38, 0.32, 0.28],
  "sdc_firstCycle": [45.2, 42.1, 38.9],
  "sdc_lastCycle": [42.1, 38.9, 35.6]
}
```

---

## Multicycle Analysis Metrics

**Source**: `analysis/energy_and_recovery/multicycle_analysis.py`  
**Stored in**: `sample_metadata.json` → `multicycle_analysis_results`  
**Total metrics**: 6 metrics (as arrays per cycle)

### Per-Cycle Metrics

All metrics are stored as arrays where each element represents a cycle.

| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `SEA_dissipation_per_cycle` | kJ/kg | Energy dissipated per cycle (SEA_load - SEA_unload) | ✓ |
| `ED_dissipation_per_cycle` | kJ/m³ | Volumetric energy dissipated per cycle | ✓ |
| `sdc_per_cycle` | % | Specific Damping Capacity: (dissipated/absorbed) × 100 | ✓ |
| `secant_modulus_per_cycle` | MPa | Secant modulus (max_stress/max_strain) per cycle | ✓ |
| `recovery_ratio_per_cycle` | % | Shape recovery: 100 - residual_strain | ✓ |
| `deformation_ratio_per_cycle` | % | Total deformation (max_strain - min_strain) | ✓ |
| `cycle_counts` | - | Number of cycles analyzed | - |

**Note**: `_std` versions available when multiple tests averaged

### Example Data Structure

```json
{
  "AL6-4x4": {
    "cycle_counts": 5,
    "SEA_dissipation_per_cycle": [2.1, 1.8, 1.6, 1.5, 1.4],
    "SEA_dissipation_per_cycle_std": [0.2, 0.15, 0.12, 0.1, 0.09],
    "sdc_per_cycle": [45.2, 42.1, 40.5, 39.8, 39.2],
    ...
  }
}
```

---

## Derived Properties

**Source**: Various analyses  
**Stored in**: Top-level `sample_metadata.json` properties

### Geometric Properties

| Property | Unit | Description | Source |
|----------|------|-------------|--------|
| `diameter` | mm | Sample diameter | Manual input |
| `height` | mm | Sample height | Manual input |
| `equivalent_area` | mm² | Cross-sectional area | Calculated |
| `volume` | mm³ | Total volume | Calculated |
| `mass` | g | Sample mass | Manual input |
| `relative_density` | - | ρ*/ρs (foam density / solid density) | Calculated |

### Architectural Properties

| Property | Type | Description | Source |
|----------|------|-------------|--------|
| `architecture_type` | String | e.g., "woven", "auxetic", "lattice" | Manual |
| `fabrication_type` | String | "woven", "braided", "3D-printed" | Manual |
| `braid_angle` | degrees | Angle of braid (braided samples) | Manual |
| `fiber_radius` | mm | Radius of individual fibers | Manual |
| `fiber_gap` | mm | Gap between fibers | Manual |
| `num_fibers` | - | Number of fibers in structure | Manual |
| `unit_cells_x` | - | Unit cells in X direction | Manual |
| `unit_cells_y` | - | Unit cells in Y direction | Manual |
| `total_unit_cells` | - | Total unit cells | Calculated |

### Material Properties

| Property | Type | Description | Source |
|----------|------|-------------|--------|
| `material_name` | String | Base material (e.g., "Paper") | Manual |

---

## Impact Metrics

Impact analyses are organized as a Phase 2 family and are written under **separate** `sample_metadata.json` keys to keep metric groups distinct:

- `impact-energy`: energy dissipation / absorption / recovery metrics
- `impact-force`: force and efficiency metrics
- `impact-kinematics`: kinematic and rebound metrics

Impact analyses optionally use instrument channels when present in the Impact CSVs:

- `Calculated energy (J)`
- `Calculated velocity (m/s)`
- `Calculated impulse (Ns)`

### 1) Impact Energy Dissipation Metrics

**Source**: `analysis/impact/energy.py`
**Stored in**: `sample_metadata.json` → `impact-energy`

Metrics are aggregated per **impact energy** with mean/std across replicates when available. Core outputs include:

| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `impact_energy_J` | J | Impact energy levels present for the sample type | - |
| `U_peak_J` | J | Absorbed energy up to peak force (idx_f_peak) | ✓ |
| `U_post_peak_J` | J | Additional absorbed energy from peak force to first return to zero force (idx_f_first0) | ✓ |
| `U_abs_total_J` (alias `U_abs_J`) | J | Total absorbed energy (U_peak + U_post-peak) | ✓ |
| `U_rec_J` | J | Recovery energy (rebound-only; 0 if no rebound) | ✓ |
| `U_diss_J` | J | Dissipated energy (U_abs_total − U_rec) | ✓ |
| `eta` | - | Hysteresis ratio (U_diss / U_abs_total) | ✓ |
| `SEA_abs_J_g` | J/g | Specific absorbed energy (U_abs_total / mass_g) | ✓ |
| `U_abs_over_E` | - | Normalized absorbed energy (U_abs_total / E_impact) | ✓ |

Instrument-only and comparison metrics are also stored when `Calculated energy (J)` is present (e.g., `U_abs_total_calc_J`, `U_diss_calc_J`, and deltas vs our integration).

### 2) Impact Force and Efficiency Metrics

**Source**: `analysis/impact/force_and_efficiency.py`
**Stored in**: `sample_metadata.json` → `impact-force`

| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `F_peak_N_normalized` | N (normalized) | Peak impact force during the primary pulse | ✓ |
| `F_avg_N_normalized` | N (normalized) | Average force defined as U_abs_total / delta_max | ✓ |
| `DLE` | - | Dynamic load efficiency (F_avg / F_peak) | ✓ |
| `phi` | - | Densification strain/ratio (post-peak crush extent) | ✓ |

### 3) Impact Kinematic and Rebound Metrics

**Source**: `analysis/impact/kinematic.py`
**Stored in**: `sample_metadata.json` → `impact-kinematics`

| Metric | Unit | Description | Has Std |
|--------|------|-------------|---------|
| `delta_max_mm` | mm | Maximum crush displacement (idx_delta_max; equals idx_global_max_disp) | ✓ |
| `delta_res_mm` | mm | Residual displacement at first return-to-zero force after delta_max (idx_f_first0) | ✓ |
| `delta_reb_mm` | mm | Rebound distance from delta_max to separation (0 if no rebound) | ✓ |
| `v_impact_m_s` | m/s | Impact velocity at contact onset (force rises rapidly) | ✓ |
| `v_reb_m_s` | m/s | Maximum rebound velocity magnitude between delta_max and separation | ✓ |
| `e_energy` | - | Energy-based restitution: sqrt(U_rec / U_abs_total) | ✓ |
| `e_vel` | - | Velocity-based restitution: |v_reb| / |v_impact| | ✓ |
| `J_total_Ns` | Ns | Total impulse from instrument channel at idx_f_first0 | ✓ |

---

## Summary

### Total Metrics by Category

| Category | Property Name | Number of Metrics | Has Std Deviation |
|----------|--------------|-------------------|-------------------|
| **Stiffness** | `modulus_features` | ~20 | Yes (10 pairs) |
| **Energy & Recovery** | `energy_and_recovery_features` | 144 | Yes (72 std arrays) |
| **Friction** | `friction_features` + JSON | 5 derived + 11 referenced | No |
| **Multicycle** | `multicycle_analysis_results` | 7 base + arrays | Yes (6 with std) |
| **Impact (Phase 2)** | `impact-energy` / `impact-force` / `impact-kinematics` | per-impact-energy arrays | Yes |
| **Ashby Derived** | Top-level properties | 5 | Yes (2 with std) |
| **Geometric** | Top-level properties | 10 | No |
| **Architectural** | Top-level properties | 11 | No |
| **Total** | - | **~212 metrics** | - |

### Metric Types

#### By Data Structure
- **Scalar values**: ~30 (single values per sample)
- **Value triplets** (mean, std, strain): ~48 sets (144 values)
- **Value pairs** (mean, std): ~10 sets (20 values)
- **Arrays** (per-cycle): 6 base metrics + std versions

#### By Physical Quantity
- **Strain-based**: 12 metrics
- **Stress-based**: 2 metrics
- **Modulus-based**: 10 metrics
- **Energy-based**: 144 metrics (SEA, ED, efficiency)
- **Cyclic behavior**: 12 metrics (6 × 2 for mean/std)
- **Geometric/architectural**: 21 properties

### Coverage by Test Type

| Test Type | Metrics Extracted | Analysis Module |
|-----------|------------------|-----------------|
| **Breakage** | - Stiffness (20)<br>- Energy & Recovery (144) | `modulus_variation_analysis.py`<br>`absorption_analysis.py` |
| **Cycle** | Included in Energy & Recovery | `absorption_analysis.py` |
| **MultiCycles** | - Multicycle behavior (13 total: 7 base + 6 std)<br>- Friction metrics (16 total: 5 derived + 11 referenced) | `multicycle_analysis.py`<br>`friction_analysis.py` |
| **Impact** | - Energy dissipation<br>- Force/efficiency<br>- Kinematics/rebound | `impact/energy.py`<br>`impact/force_and_efficiency.py`<br>`impact/kinematic.py` |

### Visualization Outputs

Each analysis generates comparison plots:

#### Stiffness Analysis
- Modulus evolution vs strain
- Ashby charts (modulus vs density)
- Safe operating range analysis
- **Total plots**: ~15 per analysis run

#### Energy & Recovery Analysis
- SEA, ED, efficiency vs strain
- Bar plots at intervals and key strains
- Comparison across sample types
- **Total plots**: ~30 per analysis run

#### Friction Analysis
- Contact sites vs unit cells (bar + scatter)
- Contact site density vs unit cells (bar + scatter)  
- Stiffness contrast ratio vs contact sites (bar + scatter)
- Cooperative gain factor vs contact sites (bar + scatter)
- Yield stress vs contact sites (bar + scatter)
- Plateau modulus vs contact sites (bar + scatter)
- SEA dissipation first/last cycle vs unit cells (first-last comparison)
- ED dissipation first/last cycle vs unit cells (first-last comparison)
- SDC first/last cycle vs unit cells (first-last comparison)
- Frictional synergy (ψ) first/last cycle vs unit cells (first-last comparison)
- Topological locking efficiency (λ) vs contact site density (bar + scatter)
- **Total plots**: ~17 per analysis run (7 bar+scatter pairs + 3 first-last comparisons)

#### Multicycle Analysis
- Per-metric evolution across cycles
- **4 plots per metric** × 6 metrics = **24 plots per analysis run**
  - Bar plot (linear)
  - Bar plot (log)
  - XY evolution (linear)
  - XY evolution (log)

---

## Metrics Access Pattern

### Via Python

```python
from core.sample_metadata import GetSampleMetadata

# Load metadata
metadata = GetSampleMetadata('AL6-4x4', 'config_jsons/sample_metadata.json')

# Access stiffness metrics
yield_strain = metadata['modulus_features']['yield_strain']
plateau_modulus = metadata['modulus_features']['plateau_modulus']

# Access energy & recovery metrics (array-based)
sea_at_80_percent = metadata['energy_and_recovery_features']['SEA_full_percent'][3]  # index 3 = 80%
sea_at_yield = metadata['energy_and_recovery_features']['SEA_full_key'][0]  # index 0 = yield
sea_at_yield_std = metadata['energy_and_recovery_features']['SEA_full_key_std'][0]

# Access friction metrics
cs = metadata['friction_features']['cs']
psi_first = metadata['friction_features']['psi_firstCycle']
lambda_value = metadata['friction_features']['lambda_value']

# Access multicycle metrics
sdc_per_cycle = metadata['multicycle_analysis_results']['sdc_per_cycle']
cycle_count = metadata['multicycle_analysis_results']['cycle_counts']

# Access derived properties
safe_range = metadata['safe_operating_range']
effective_modulus = metadata['effective_modulus']
```

### Via JSON

```bash
jq '.samples."AL6-4x4".modulus_features.yield_strain' sample_metadata.json
jq '.samples."AL6-4x4".energy_and_recovery_features.SEA_full_percent[3]' sample_metadata.json
jq '.samples."AL6-4x4".energy_and_recovery_features.SEA_full_key[0]' sample_metadata.json
jq '.samples."AL6-4x4".friction_features.cs' sample_metadata.json
jq '.samples."AL6-4x4".multicycle_analysis_results.sdc_per_cycle' sample_metadata.json
```

**Note**: Energy & recovery metrics are stored as arrays. Use array indexing: `[0]`=20%/yield, `[1]`=40%/jamming, `[2]`=60%, `[3]`=80%/total, `[4]`=100%. Additional friction metrics (stiffness_contrast_ratio, cooperative_gain_factor, dissipation values, etc.) are saved to the JSON results file in the `all_metrics` section for analysis traceability.

---

## Quality Control

### Statistical Rigor
- All metrics with multiple tests include **mean** and **standard deviation**
- Outlier handling in curve sampling
- Consistent strain intervals for comparison

### Validation
- Modulus calculations validated against manual checks
- Energy integration verified with numerical methods
- Cycle counting validated against raw data inspection

### Reproducibility
- All analyses use configuration files
- Random seed controlled for sampling
- Results saved to JSON for archival

---

## Future Extensions

### Potential Additional Metrics
1. **Anisotropy analysis**: Directional stiffness variation
2. **Topology metrics**: Connectivity, porosity
3. **Fatigue analysis**: Long-term cyclic degradation
4. **Rate-dependent behavior**: Strain rate effects
5. **Hysteresis analysis**: Loop area, shape factors

### Analysis Enhancements
1. Machine learning feature extraction
2. Multi-objective optimization metrics
3. Failure prediction indicators
4. Microstructure-property correlations

---

## References

### Analysis Modules
- `analysis/stiffness/modulus_variation_analysis.py`: Stiffness characterization
- `analysis/stiffness/ashby_analysis.py`: Material selection charts
- `analysis/energy_and_recovery/absorption_analysis.py`: Energy metrics
- `analysis/energy_and_recovery/multicycle_analysis.py`: Cyclic behavior
- `analysis/friction/friction_analysis.py`: Friction and damping metrics

### Configuration
- `config_jsons/Architected_Straight/analysis_config.json`: Analysis settings
- `config_jsons/Architected_Straight/sample_metadata.json`: Results storage
- `config_jsons/Architected_Straight/plot_config.json`: Visualization settings

---

*End of Report*
