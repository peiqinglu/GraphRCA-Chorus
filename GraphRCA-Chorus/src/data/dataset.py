"""
Dataset Utilities for GraphRCA-Chorus

Provides data loading and preprocessing for microservice RCA datasets.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import json
from pathlib import Path
import random


class RCADataset(Dataset):
    """
    Dataset for Root Cause Analysis.

    Loads and preprocesses microservice monitoring data including:
    - Service dependency graphs
    - Metrics time series
    - Log entries
    - Distributed traces
    """

    def __init__(
        self,
        data_path: str,
        hidden_dim: int = 128,
        max_nodes: int = 100,
        max_logs: int = 50,
        max_trace_len: int = 50,
        transform=None
    ):
        self.data_path = Path(data_path)
        self.hidden_dim = hidden_dim
        self.max_nodes = max_nodes
        self.max_logs = max_logs
        self.max_trace_len = max_trace_len
        self.transform = transform

        # Load data
        self.samples = self._load_data()

    def _load_data(self) -> List[Dict]:
        """Load data from files."""
        samples = []

        if self.data_path.is_file():
            with open(self.data_path, 'r') as f:
                samples = json.load(f)
        else:
            # Load from directory
            for file in self.data_path.glob('*.json'):
                with open(file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        samples.extend(data)
                    else:
                        samples.append(data)

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # Parse service graph
        nodes = sample.get('nodes', [])
        edges = sample.get('edges', [])
        num_nodes = len(nodes)

        # Node features
        node_features = torch.zeros(num_nodes, self.hidden_dim)
        for i, node in enumerate(nodes):
            if 'features' in node:
                feat = torch.tensor(node['features'][:self.hidden_dim])
                node_features[i, :len(feat)] = feat

        # Edge index and types
        edge_list = []
        edge_types = []
        for edge in edges:
            src, dst = edge['source'], edge['target']
            edge_list.append([src, dst])
            edge_types.append(edge.get('type', 0))

        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t()
            edge_type = torch.tensor(edge_types, dtype=torch.long)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_type = torch.zeros(0, dtype=torch.long)

        # Affected mask
        affected_nodes = sample.get('affected_nodes', [])
        affected_mask = torch.zeros(num_nodes, dtype=torch.bool)
        for node_idx in affected_nodes:
            if node_idx < num_nodes:
                affected_mask[node_idx] = True

        # Evidence features (metrics, logs, traces)
        metrics_evidence = torch.tensor(
            sample.get('metrics_evidence', [0.0] * self.hidden_dim),
            dtype=torch.float32
        )[:self.hidden_dim]

        log_evidence = torch.tensor(
            sample.get('log_evidence', [0.0] * self.hidden_dim),
            dtype=torch.float32
        )[:self.hidden_dim]

        trace_evidence = torch.tensor(
            sample.get('trace_evidence', [0.0] * self.hidden_dim),
            dtype=torch.float32
        )[:self.hidden_dim]

        # Pad to hidden_dim if needed
        if len(metrics_evidence) < self.hidden_dim:
            metrics_evidence = F.pad(
                metrics_evidence,
                (0, self.hidden_dim - len(metrics_evidence))
            )
        if len(log_evidence) < self.hidden_dim:
            log_evidence = F.pad(
                log_evidence,
                (0, self.hidden_dim - len(log_evidence))
            )
        if len(trace_evidence) < self.hidden_dim:
            trace_evidence = F.pad(
                trace_evidence,
                (0, self.hidden_dim - len(trace_evidence))
            )

        # Root cause label
        label = torch.tensor(sample.get('root_cause', 0), dtype=torch.long)

        result = {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_type': edge_type,
            'affected_mask': affected_mask,
            'metrics_evidence': metrics_evidence,
            'log_evidence': log_evidence,
            'trace_evidence': trace_evidence,
            'labels': label,
            'num_nodes': num_nodes
        }

        if self.transform:
            result = self.transform(result)

        return result


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching graph data.

    Handles variable-sized graphs by stacking with offset indices.
    """
    # Collect tensors
    node_features_list = []
    edge_index_list = []
    edge_type_list = []
    affected_mask_list = []
    batch_indices = []

    node_offset = 0

    for i, sample in enumerate(batch):
        num_nodes = sample['num_nodes']

        node_features_list.append(sample['node_features'])
        edge_index_list.append(sample['edge_index'] + node_offset)
        edge_type_list.append(sample['edge_type'])
        affected_mask_list.append(sample['affected_mask'])
        batch_indices.extend([i] * num_nodes)

        node_offset += num_nodes

    return {
        'node_features': torch.cat(node_features_list, dim=0),
        'edge_index': torch.cat(edge_index_list, dim=1),
        'edge_type': torch.cat(edge_type_list, dim=0),
        'affected_mask': torch.cat(affected_mask_list, dim=0),
        'batch': torch.tensor(batch_indices, dtype=torch.long),
        'metrics_evidence': torch.stack([s['metrics_evidence'] for s in batch]),
        'log_evidence': torch.stack([s['log_evidence'] for s in batch]),
        'trace_evidence': torch.stack([s['trace_evidence'] for s in batch]),
        'labels': torch.stack([s['labels'] for s in batch])
    }


def create_dataloaders(
    train_path: str,
    val_path: str,
    batch_size: int = 16,
    hidden_dim: int = 128,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.

    Args:
        train_path: Path to training data
        val_path: Path to validation data
        batch_size: Batch size
        hidden_dim: Hidden dimension for features
        num_workers: Number of data loading workers

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = RCADataset(train_path, hidden_dim=hidden_dim)
    val_dataset = RCADataset(val_path, hidden_dim=hidden_dim)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers
    )

    return train_loader, val_loader


def generate_sample_data(
    num_samples: int = 100,
    num_services: int = 20,
    hidden_dim: int = 128,
    output_path: str = './data/sample_data.json'
) -> None:
    """
    Generate sample data for testing.

    Args:
        num_samples: Number of samples to generate
        num_services: Number of services in the system
        hidden_dim: Feature dimension
        output_path: Output file path
    """
    service_names = [f"service_{i}" for i in range(num_services)]
    edge_types = ['sync_call', 'async_msg', 'shared_resource', 'temporal', 'causal']

    samples = []

    for _ in range(num_samples):
        # Generate random graph
        num_nodes = random.randint(10, num_services)
        nodes = []

        for i in range(num_nodes):
            nodes.append({
                'id': i,
                'name': service_names[i],
                'type': random.choice(['api', 'database', 'cache', 'queue', 'compute']),
                'features': np.random.randn(hidden_dim).tolist()
            })

        # Generate edges (ensure connectivity)
        edges = []
        for i in range(1, num_nodes):
            # Connect to a random previous node
            src = random.randint(0, i - 1)
            edges.append({
                'source': src,
                'target': i,
                'type': random.randint(0, len(edge_types) - 1)
            })

        # Add some random edges
        for _ in range(num_nodes // 2):
            src = random.randint(0, num_nodes - 1)
            dst = random.randint(0, num_nodes - 1)
            if src != dst:
                edges.append({
                    'source': src,
                    'target': dst,
                    'type': random.randint(0, len(edge_types) - 1)
                })

        # Select affected nodes and root cause
        root_cause = random.randint(0, num_nodes - 1)
        num_affected = random.randint(1, min(5, num_nodes))
        affected_nodes = [root_cause]

        # Propagate from root cause
        for edge in edges:
            if edge['source'] == root_cause and len(affected_nodes) < num_affected:
                affected_nodes.append(edge['target'])

        samples.append({
            'nodes': nodes,
            'edges': edges,
            'affected_nodes': affected_nodes,
            'root_cause': root_cause,
            'metrics_evidence': np.random.randn(hidden_dim).tolist(),
            'log_evidence': np.random.randn(hidden_dim).tolist(),
            'trace_evidence': np.random.randn(hidden_dim).tolist()
        })

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(samples, f, indent=2)

    print(f"Generated {num_samples} samples to {output_path}")


# Import F for pad operation
import torch.nn.functional as F
