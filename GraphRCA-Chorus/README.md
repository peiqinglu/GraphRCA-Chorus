# GraphRCA-Chorus

A choreographed multi-agent system that leverages graph-transformer architectures and Llama-3 large language models for root cause analysis in microservice environments.

## Overview

GraphRCA-Chorus introduces a novel approach to root cause analysis by combining:

- **Graph-Transformer Backbone**: Processes heterogeneous observability data (metrics, logs, traces) as interconnected graph structures
- **Choreographed Multi-Agent System**: Decentralized agents powered by Llama-3-8B that communicate through message-passing protocols
- **Self-Organizing Consensus**: Agents dynamically adjust their beliefs based on local evidence and neighbor communications
- **Retrieval-Augmented Generation**: Leverages historical fault patterns for improved diagnosis
- **Contrastive Learning**: Distinguishes between normal and anomalous system states

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     GraphRCA-Chorus System                       │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Metrics Agent│  │  Logs Agent  │  │ Traces Agent │          │
│  │  (Llama-3)   │  │  (Llama-3)   │  │  (Llama-3)   │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│         └────────────┬────┴────┬────────────┘                   │
│                      │         │                                │
│              ┌───────▼─────────▼───────┐                        │
│              │  Choreographed Protocol  │                        │
│              │    (Message Passing)     │                        │
│              └───────────┬─────────────┘                        │
│                          │                                      │
│              ┌───────────▼─────────────┐                        │
│              │  Graph-Transformer      │                        │
│              │      Backbone           │                        │
│              └───────────┬─────────────┘                        │
│                          │                                      │
│              ┌───────────▼─────────────┐                        │
│              │  Self-Organizing        │                        │
│              │     Consensus           │                        │
│              └───────────┬─────────────┘                        │
│                          │                                      │
│                          ▼                                      │
│              ┌─────────────────────────┐                        │
│              │   Root Cause Ranking    │                        │
│              └─────────────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

## Installation

### Requirements

- Python 3.9+
- CUDA 11.8+ (for GPU support)
- 16GB+ RAM (32GB recommended)
- GPU with 24GB+ VRAM for Llama-3-8B (or use 8-bit quantization)

### Setup

```bash
# Clone the repository
git clone https://github.com/your-username/GraphRCA-Chorus.git
cd GraphRCA-Chorus

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Sample Data

```bash
python main.py generate --num_samples 1000 --output ./data/train.json
python main.py generate --num_samples 200 --output ./data/val.json
```

### 2. Train the Model

```bash
python main.py train \
    --config config/config.yaml \
    --train_data ./data/train.json \
    --val_data ./data/val.json \
    --output_dir ./outputs
```

### 3. Evaluate

```bash
python main.py evaluate \
    --config config/config.yaml \
    --checkpoint ./outputs/best_model.pt \
    --test_data ./data/test.json
```

### 4. Run Inference

```bash
python main.py inference \
    --config config/config.yaml \
    --checkpoint ./outputs/best_model.pt \
    --input ./data/sample/train_sample.json \
    --top_k 5
```

## Project Structure

```
GraphRCA-Chorus/
├── config/
│   └── config.yaml              # Configuration file
├── data/
│   └── sample/                  # Sample data
├── src/
│   ├── models/
│   │   ├── graph_transformer.py # Graph-Transformer backbone
│   │   ├── llama_agent.py       # Llama-3 based agents
│   │   ├── communication.py     # Choreographed protocol
│   │   ├── consensus.py         # Self-organizing consensus
│   │   ├── rag_retriever.py     # RAG for fault patterns
│   │   ├── contrastive.py       # Contrastive learning
│   │   ├── gru_refinement.py    # GRU-based refinement
│   │   ├── lora_adapter.py      # LoRA fine-tuning
│   │   ├── experience_replay.py # Priority-based replay
│   │   └── graphrca_chorus.py   # Main model
│   ├── baselines/
│   │   ├── microrca.py          # MicroRCA baseline
│   │   ├── causalrca.py         # CausalRCA baseline
│   │   ├── cloudranger.py       # CloudRanger baseline
│   │   ├── rcacopilot.py        # RCACopilot baseline
│   │   ├── tracerca.py          # TraceRCA baseline
│   │   └── logparserrca.py      # LogParser-RCA baseline
│   ├── data/
│   │   └── dataset.py           # Dataset utilities
│   └── training/
│       └── trainer.py           # Training pipeline
├── main.py                      # Entry point
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## Key Components

### Graph-Transformer Backbone

The unified graph-transformer processes all observability data as interconnected graphs:

```python
from src.models import UnifiedGraphTransformer

# Create graph transformer
transformer = UnifiedGraphTransformer(
    node_input_dim=128,
    hidden_dim=256,
    num_heads=4,
    num_layers=3,
    edge_dim=64,
    num_edge_types=5
)

# Process graph
outputs = transformer(
    x=node_features,
    edge_index=edge_index,
    edge_type=edge_type
)
```

### Llama-3 Agents

Each agent is powered by a fine-tuned Llama-3-8B model:

```python
from src.models import LlamaAgent, MultiAgentSystem

# Create agent system
agents = MultiAgentSystem(
    agent_configs=[
        {'id': 'metrics', 'type': 'metrics'},
        {'id': 'logs', 'type': 'logs'},
        {'id': 'traces', 'type': 'traces'}
    ],
    model_name="meta-llama/Meta-Llama-3-8B",
    lora_config={'r': 32, 'lora_alpha': 64}
)
```

### Self-Organizing Consensus

Agents reach consensus through distributed optimization:

```python
from src.models import SelfOrganizingConsensus

consensus = SelfOrganizingConsensus(
    agent_ids=['agent_0', 'agent_1', 'agent_2'],
    hidden_dim=256,
    num_classes=50
)

final_states, info = consensus.run_consensus(
    initial_states=states,
    observations=observations,
    adjacency=adjacency
)
```

## Baseline Models

The repository includes implementations of baseline methods:

| Model | Description |
|-------|-------------|
| MicroRCA | PageRank-based analysis on service dependency graphs |
| CausalRCA | Causal inference for root cause identification |
| CloudRanger | Random walk with restart approach |
| RCACopilot | GPT-4 based analysis with RAG |
| TraceRCA | Distributed trace pattern analysis |
| LogParser-RCA | Log parsing and pattern mining |

### Running Baselines

```python
from src.baselines import MicroRCA, train_microrca

# Create and train baseline
model = MicroRCA(hidden_dim=128, num_components=50)
best_acc = train_microrca(model, train_loader, val_loader)
```

## Configuration

Key configuration options in `config/config.yaml`:

```yaml
model:
  hidden_dim: 256
  num_heads: 4
  num_layers: 3

lora:
  r_total: 32
  lora_alpha: 64

agent:
  num_agents: 5

training:
  batch_size: 16
  learning_rate: 1e-4
  num_epochs: 50
```

## Evaluation Metrics

- **A@1, A@5**: Top-k accuracy for root cause identification
- **MAP**: Mean Average Precision
- **MTTD**: Mean Time to Detection
- **CS**: Convergence Speed

## Performance

Results on benchmark datasets:

| Dataset | A@1 | A@5 | MAP |
|---------|-----|-----|-----|
| Train-Ticket | 76.8 | 92.7 | 82.3 |
| Online-Boutique | 72.1 | 90.4 | 78.6 |
| Sock-Shop | 64.3 | 85.7 | 71.5 |

## Citation

```bibtex
@article{graphrca-chorus,
  title={GraphRCA-Chorus: Choreographed Multi-Agent Root Cause Analysis with Graph-Transformer and LLM},
  author={Author Names},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Meta AI for the Llama-3 model
- PyTorch Geometric for graph neural network implementations
- Hugging Face for transformers and PEFT libraries
