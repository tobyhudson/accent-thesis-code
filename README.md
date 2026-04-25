# Code and Analysis Scripts for "Prominence and Accentuation in Indo-European" (DPhil Thesis)

This repository contains the computational analysis code supporting the doctoral thesis on Indo-European accentuation by T. H. Hudson (University of Oxford, 2026).

## Repository Structure

```
├── ch3_trisyllables/          # Chapter 3: Trisyllabic word analysis
│   └── trisyllables_analysis.py
├── ch3_pentasyllables/        # Chapter 3: Pentasyllabic word analysis
│   ├── clustering_analysis.py
│   ├── parameter_sweep.py
│   └── prosody_visualization.py
├── ch4_abm/                   # Chapter 4: Agent-based model
│   ├── model.py
│   └── sequencer.py
└── ch7_ot_analysis/           # Chapter 7: OT constraint ranking
    └── constraint_ranking.py
```

## Requirements

### Python Version
- Python 3.9 or higher

### Dependencies
Install all dependencies with:
```bash
pip install -r requirements.txt
```

Core packages:
- `numpy` — numerical computing
- `scipy` — optimization and statistics
- `pandas` — data manipulation
- `matplotlib` — visualization
- `mesa` — agent-based modeling (Ch4 only)

## Usage

### Chapter 3: Trisyllables Analysis

Fits a coupled network model to prosodic data from 3-syllable words (Czech/Polish).

```bash
cd ch3_trisyllables
python trisyllables_analysis.py
```

**Input:** CSV files with rows = words, columns = syllable measurements (no header)

**Output:** For each CSV:
- Optimized α (forward coupling) and β (backward coupling) parameters
- Fitted vs observed plot
- Error landscape visualization

### Chapter 3: Pentasyllables Analysis

Three-stage analysis of 5-syllable word prosody:

**Stage 1: Clustering**
```bash
cd ch3_pentasyllables
python clustering_analysis.py
```
- Groups words by prosodic shape using k-means
- Evaluates cluster quality (silhouette, Calinski-Harabasz, Davies-Bouldin)
- Outputs: `cluster_outputs/wordshape_report_*.pdf`

**Stage 2: Parameter Sweep**
```bash
python parameter_sweep.py
```
- Sweeps network parameters (α, β, activation position/value) across stress patterns
- Identifies parameter configurations matching observed prosody

**Stage 3: Visualization**
```bash
python prosody_visualization.py
```
- Generates 3D prosody surfaces and overlaid cue trajectories
- Outputs: `prosody_outputs/*.png`

### Chapter 4: Agent-Based Model

Simulates phonetic drift leading to stress retraction (de Saussure-Pedersen shift).

```bash
cd ch4_abm
python sequencer.py
```

**Output:** 
- `abm_retraction_output.png` — syllable duration trajectories showing gradual shift
- Console output tracking simulation progress

**Parameters** (edit in `sequencer.py`):
- `n_agents`: Population size (default 50)
- `n_steps`: Simulation length (default 5000)

### Chapter 7: OT Constraint Ranking

Finds optimal Optimality Theory constraint rankings for PIE athematic noun paradigms.

```bash
cd ch7_ot_analysis
python constraint_ranking.py
```

**Input:** `data-csv.csv` (athematic noun data with accent/syncope/ablaut patterns)

**Output:**
- Best constraint ranking (printed to console)
- Number of correctly predicted forms

## Data Files

Data files are **not included** in this repository. The thesis describes data collection procedures for:
- Ch3: Prosodic measurements from Czech/Polish words
- Ch7: PIE athematic noun reconstructions

Contact the author for data access.

## Reproducibility Notes

### Chapter 3

The trisyllables and pentasyllables analyses use deterministic optimization (Nelder-Mead for trisyllables, k-means++ with fixed seed for pentasyllables). Results should be exactly reproducible given identical input CSV files.

### Chapter 4

The ABM uses stochastic processes (Brownian noise, random agent selection). Set `random.seed()` and `np.random.seed()` in `model.py` for reproducibility, but note that exact trajectories will vary due to the inherently chaotic dynamics of the system.

### Chapter 7

The OT ranking search samples 25 permutations per constraint subset. Increase sampling for more thorough search at cost of runtime.

## Citation

If you use this code, please cite:

```
Hudson, T. H. (2026). Prominence and Accentuation in Indo-European: 
A Phonetic and Typological Perspective. DPhil thesis, University of Oxford.
```

Code archive DOI: `10.5281/zenodo.[XXXXX]` *(to be added upon deposit)*

## License

This code is released under the MIT License. See `LICENSE` for details.

## Contact

Toby Hudson  
University of Oxford  
toby.hudson@ling-phil.ox.ac.uk

## Acknowledgments

Ch3 analyses developed with input from John Coleman.  
Ch4 ABM architecture benefited from discussions with Dragos Gorduza, Botos Csaba, and Jishnu Mukhoti.  
Computational resources for Ch4 provided by Hossein Rafipoor (laboratory cluster scheduling).

---

**Last updated:** April 2026
