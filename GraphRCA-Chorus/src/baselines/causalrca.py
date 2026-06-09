"""
CausalRCA Baseline Model

CausalRCA uses causal inference techniques to identify root causes
by constructing and analyzing causal graphs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


class CausalDiscovery(nn.Module):
    """
    Neural network for causal graph discovery.

    Learns to predict causal relationships between services
    based on observational data.
    """

    def __init__(self, hidden_dim: int, num_nodes: int):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes

        # Encoder for node features
        self.node_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Edge predictor (pairwise)
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        node_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict causal adjacency matrix.

        Args:
            node_features: Node features [N, hidden_dim]

        Returns:
            Causal adjacency matrix [N, N]
        """
        num_nodes = node_features.size(0)

        # Encode nodes
        encoded = self.node_encoder(node_features)

        # Compute pairwise edge probabilities
        adj = torch.zeros(num_nodes, num_nodes, device=node_features.device)

        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    pair = torch.cat([encoded[i], encoded[j]], dim=-1)
                    adj[i, j] = self.edge_predictor(pair)

        return adj


class CausalRCA(nn.Module):
    """
    CausalRCA: Causal-based Root Cause Analysis.

    Uses causal discovery to build causal graphs and
    intervention-based reasoning for root cause identification.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_components: int = 50,
        max_nodes: int = 100
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components

        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Causal discovery module
        self.causal_discovery = CausalDiscovery(hidden_dim, max_nodes)

        # Intervention effect estimator
        self.intervention_estimator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Anomaly detector
        self.anomaly_detector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Root cause classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_components)
        )

    def compute_intervention_effects(
        self,
        node_features: torch.Tensor,
        causal_adj: torch.Tensor,
        anomaly_scores: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute intervention effects for each node.

        Estimates how much intervening on each node would
        reduce overall system anomaly.

        Args:
            node_features: Node features [N, hidden_dim]
            causal_adj: Causal adjacency matrix [N, N]
            anomaly_scores: Anomaly scores for each node [N]

        Returns:
            Intervention effect scores [N]
        """
        num_nodes = node_features.size(0)
        effects = torch.zeros(num_nodes, device=node_features.device)

        for i in range(num_nodes):
            # Get downstream nodes (those caused by i)
            downstream = causal_adj[i]

            # Estimate effect of intervening on node i
            weighted_anomaly = (downstream * anomaly_scores).sum()
            effects[i] = weighted_anomaly

        return effects

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            node_features: Node features [N, hidden_dim]
            edge_index: Graph connectivity [2, E]
            batch: Batch indices [N]

        Returns:
            Dictionary with predictions
        """
        num_nodes = node_features.size(0)

        # Encode features
        encoded = self.encoder(node_features)

        # Discover causal structure
        causal_adj = self.causal_discovery(encoded)

        # Compute anomaly scores
        anomaly_scores = self.anomaly_detector(encoded).squeeze(-1)

        # Compute intervention effects
        intervention_effects = self.compute_intervention_effects(
            encoded, causal_adj, anomaly_scores
        )

        # Combine for classification
        combined = torch.cat([
            encoded,
            intervention_effects.unsqueeze(-1)
        ], dim=-1)

        # Weighted pooling by intervention effects
        weights = F.softmax(intervention_effects, dim=0).unsqueeze(-1)
        graph_emb = (combined * weights).sum(dim=0)

        # Classify
        logits = self.classifier(graph_emb)
        predictions = F.softmax(logits, dim=-1)

        return {
            'logits': logits.unsqueeze(0),
            'predictions': predictions.unsqueeze(0),
            'causal_adjacency': causal_adj,
            'anomaly_scores': anomaly_scores,
            'intervention_effects': intervention_effects
        }


def train_causalrca(
    model: CausalRCA,
    train_loader,
    val_loader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """Train CausalRCA model."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                node_features=batch['node_features'],
                edge_index=batch['edge_index']
            )

            # Classification loss
            cls_loss = criterion(outputs['logits'], batch['labels'])

            # DAG constraint (acyclicity regularization)
            adj = outputs['causal_adjacency']
            dag_loss = torch.trace(torch.matrix_exp(adj * adj)) - adj.size(0)

            loss = cls_loss + 0.01 * dag_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Evaluate
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}

                outputs = model(
                    node_features=batch['node_features'],
                    edge_index=batch['edge_index']
                )

                pred = outputs['predictions'].argmax(dim=-1)
                correct += (pred == batch['labels']).sum().item()
                total += batch['labels'].size(0)

        acc = correct / total
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'causalrca_best.pt')

    return best_acc
