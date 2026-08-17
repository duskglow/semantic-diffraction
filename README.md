# Semantic Diffraction: Behavioral Mapping of Associative Conceptual Pathways in LLMs

**KoirenAI Research, with assistance from Claude Sonnet 4.6 (Anthropic)**

## What This Is

This repository contains the dataset, scripts, and analysis from a research project 
exploring whether the associative structure of large language model latent spaces can be probed 
behaviorally — without access to model weights, activations, or internal representations.

The methodology, which we call **semantic diffraction**, works by applying heuristic boundary 
constraints to model outputs: asking models to find non-trivial semantic associations between 
unrelated domains while explicitly excluding both obvious high-probability connections and 
noise-level low-probability ones. This forces the model to navigate intermediate conceptual 
territory, with extended thinking tokens serving as behavioral logs of the associative search process.

This is preliminary research. The dataset is released as-is, including failures, intermediate 
artifacts, and methodological dead ends, so that others can replicate, extend, or critique the work.

A formal writeup is in progress. A blog post describing the methodology and findings is 
(or will be shortly) available at [koiren.ai](https://koiren.ai).

## Hardware

- **Lilypad**: Custom desktop, Ryzen 9, NVIDIA V100 32GB (primary inference)
- **Primary model**: Qwen3.5:9b via Ollama
- **Traversal extraction model**: GLM5.1 via Ollama cloud
- **Embedding model**: nomic-embed-text via Ollama

Everything runs on consumer/prosumer hardware. No cloud GPU required for the collection pass.
No frontier GPU required for anything but research planning.

## Repository Contents

### Core Dataset
- `dewey.json` — 99 Dewey Decimal divisions used as domain taxonomy (multiples of 10, 
  "not assigned" entries removed). Division names derived from Wikipedia's List of 
  Dewey Decimal classes (CC BY-SA 4.0).
- `diffraction_final.jsonl.gz` — 4,843 valid cross-domain cluster results with thinking 
  tokens (32MB compressed, ~122MB uncompressed)
- `traversal_map.jsonl` — 4,845 traversal path extractions from GLM5.1 analysis
- `diffraction_invalid.jsonl` — 2 records that could not be repaired
- `hard_walls.jsonl` — pairs where the model produced no meaningful output

### Collection Scripts
- `process.py` — Main diffraction collection script. Runs all Dewey division pairs through 
  Qwen3.5:9b via Ollama REST API. Includes checkpointing, append-only output, and failure logging.
- `rerun.py` — Targeted rerun script for failed or invalid pairs
- `final_repair.py` — Consolidation script that deduplicates records across multiple run files 
  and repairs common malformations (array-wrapped fields, null topic fields)

### Analysis Scripts
- `run_leaf_analysis_pass.py` — Traversal path extraction. Sends each diffraction record to 
  GLM5.1 (via Ollama cloud) for structured traversal extraction. Supports configurable workers 
  (up to 10 for Ollama cloud plan). Includes checkpointing and append-only output.
- `run_analysis_pass.py` — Frequency analysis. Extracts schema nodes, waypoints, traversal 
  depth by class distance, and hard walls from traversal_map.jsonl.
- `analyze_embeddings.py` — Embedding-based clustering attempt for schema node deduplication 
  using nomic-embed-text. **Note: clustering quality was insufficient at tested thresholds 
  (0.70-0.85). LLM-based grouping is recommended instead.**

### Analysis Output
- `analysis/` — Results from run_analysis_pass.py:
  - `schema_node_frequency.jsonl` — Schema nodes ranked by distance-weighted frequency
  - `waypoint_frequency.jsonl` — Intermediate path concepts ranked by frequency
  - `depth_by_distance.jsonl` — Average traversal depth by Dewey class distance
  - `hard_walls.jsonl` — Pairs with absent confidence (traversal extraction failures)
  - `node_clusters.jsonl` — Embedding cluster results (see note above)

### Failure Artifacts (Included for Transparency)
- `failed_pairs.log` — Pairs that failed during collection (JSON parse errors, API failures)
- `traversal_failed.log` — Pairs that failed during traversal extraction

## Quick Start

### Requirements
requests
numpy

Ollama must be running locally with `qwen3.5:9b` and `nomic-embed-text` pulled.
For traversal extraction, Ollama cloud access with `glm5.1` or `kimi-k3` is required.

```bash
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

# Decompress dataset
gunzip -k diffraction_final.jsonl.gz

# Or read directly in Python without decompressing:
import gzip, json
with gzip.open('diffraction_final.jsonl.gz', 'rt') as f:
    for line in f:
        record = json.loads(line)

### Run the Collection Pass
```bash
python process.py
```

This will run all 4,851 Dewey division pairs through Qwen3.5:9b and write results to 
`diffraction_results.jsonl`. At ~80 tokens/second on a V100, expect 15-20 hours for 
the full run. Checkpointing saves progress after each successful pair.

### Run Traversal Extraction
```bash
python run_leaf_analysis_pass.py --include-thinking --workers 10
```

Requires Ollama cloud access. Rate limit is 10 concurrent workers. Checkpointing saves 
progress. Expect several hours at 10 workers.

### Run Analysis
```bash
python run_analysis_pass.py
```

Outputs to `analysis/` directory. Runs in minutes on the complete dataset.

## Dataset

The full `diffraction_final.jsonl` (122MB) is hosted on Hugging Face:
[Link TBD]

Each record contains:
```json
{
  "topic_1": "domain name",
  "topic_2": "domain name", 
  "code_1": "dewey code",
  "code_2": "dewey code",
  "pair_index": 1234,
  "confidence": "medium",
  "reasoning": "one or two sentence explanation",
  "cluster_1": "description of concept from topic_1 perspective",
  "cluster_2": "description of concept from topic_2 perspective",
  "thinking": "full extended thinking token log from Qwen3.5:9b"
}
```

Each `traversal_map.jsonl` record contains:
```json
{
  "pair_index": 1234,
  "topic_1": "domain name",
  "topic_2": "domain name",
  "code_1": "dewey code",
  "code_2": "dewey code",
  "traversal": {
    "leaf_1": "domain as model approached it",
    "leaf_2": "domain as model approached it",
    "schema_node": "abstract concept where domains met",
    "path_1": ["concept", "concept", "schema_node"],
    "path_2": ["concept", "concept", "schema_node"],
    "traversal_depth": "shallow/medium/deep",
    "confidence": "clear/ambiguous/absent",
    "additional_information": "observations that don't fit other fields"
  }
}
```

## Key Findings

**1. The methodology surfaces genuine non-obvious cross-domain structural parallels.**
The band-pass filter reliably forces navigation past obvious connections into intermediate 
conceptual territory. Representative examples:

- *Computer Science / Bible Theology*: Cryptographic checksum verification ↔ biblical 
  requirement for multiple witnesses as parallel epistemological verification protocols
- *Paleontology / Music*: Geological stratigraphy ↔ musical section structure as parallel 
  systems for organizing sequential time into discrete meaningful units
- *Philosophy / Computer Science*: Fallibilism ↔ Bayesian inference as structurally 
  isomorphic approaches to knowledge under uncertainty

**2. Thinking tokens serve as traversal logs containing signal absent from structured output.**
Extended thinking tokens contain the full associative search trajectory including evaluated 
and discarded candidates. Structured outputs collapse this to a single result. In cases of 
structured output failure, thinking tokens retain the complete traversal path.

**3. Traversal depth is invariant to domain distance.**
Across 4,845 pairs spanning Dewey class distances 0-9, average traversal depth varies from 
1.766 (same class) to 1.868 (maximum distance) — a difference of 0.1 depth units across 
the full range of domain separation. This is consistent with small-world graph connectivity 
rather than hierarchical tree structure, though RL-trained token budget patterns represent 
an alternative explanation requiring activation-level analysis to rule out.

**4. Cross-model thematic extraction recovers traversal structure from thinking tokens.**
A larger model (GLM5.1) analyzing Qwen3.5:9b thinking tokens extracts structured traversal 
paths more reliably than Qwen3.5:9b's own structured output, including in cases where the 
smaller model's structured output was malformed or incomplete.

## Known Limitations

- **Dewey instrument bias**: The 000 (Computer Science/Information) and 900 (History/Geography) 
  classes dominate maximum-distance pairs and share archival/preservation traditions, creating 
  instrument-specific signal at maximum domain distance.
- **Schema node clustering**: Embedding-based clustering at tested thresholds failed to 
  adequately merge semantically equivalent schema node labels. Frequency analysis of schema 
  nodes should be treated as preliminary.
- **Single model**: All diffraction results were generated by Qwen3.5:9b. Replication across 
  model families is required to distinguish model-specific from general findings.
- **Token budget artifacts**: Traversal depth invariance may partially reflect RL-trained 
  token budget patterns rather than underlying associative structure.
- **Thinking token faithfulness**: Extended thinking tokens may contain post-hoc 
  rationalization rather than faithful records of inference processes.

## What's Next

- Formal writeup (in progress)
- Base model vs instruct model comparison to isolate post-training effects
- Japanese language anchor run (99 pairs, Lily LoRA project relevance)
- Three-way domain diffraction experiments
- LLM-based schema node clustering to replace embedding approach

## License

Dataset and scripts released under MIT License.

## Data Sources

Domain taxonomy derived from Wikipedia's [List of Dewey Decimal classes](https://en.wikipedia.org/wiki/List_of_Dewey_Decimal_classes), 
used under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). 
The Dewey Decimal Classification system is published by OCLC; this project uses 
only the division names as topic labels as summarized on Wikipedia, not the full 
classification schedules.

## Acknowledgements
Alibaba - Qwen 3.5
zAI - GLM 5.1
Ollama - Ollama/Ollama Cloud
Anthropic - Claude Sonnet

## Citation

If you use this dataset or methodology, please cite:
KoirenAI Research (2026). Semantic Diffraction: Behavioral Mapping of Associative Conceptual
Pathways in Large Language Models. KoirenAI. https://koiren.ai/diffraction
