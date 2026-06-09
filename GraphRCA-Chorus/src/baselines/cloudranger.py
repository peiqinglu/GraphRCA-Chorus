"""
CloudRanger Baseline Model

CloudRanger uses random walk based approach on service dependency
graphs with impact propagation analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


class CloudRanger(nn.Module):
    """
    CloudRanger: Cloud-based Root Cause Analysis using Random Walk.

    Uses second-order random walk with restart to identify
    root causes based on impact propagation patterns.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_components: int = 50,
        restart_prob: float = 0.15,
        walk_length: int = 10
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.restart_prob = restart_prob
        self.walk_length = walk_length

        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Impact scorer
        self.impact_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Propagation weight learner
        self.propagation_weight = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # Classifier
        self.classifier = nn.Linear(hidden_dim, num_components)

    def compute_impact_scores(
        self,
        node_features: torch.Tensor
    ) -> torch.Tensor:
        """Compute impact scores for each node."""
        encoded = self.encoder(node_features)
        scores = self.impact_scorer(encoded)
        return scores.squeeze(-1)

    def random_walk_with_restart(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        start_probs: torch.Tensor,
        num_steps: int = 10
    ) -> torch.Tensor:
        """
        Perform random walk with restart.

        Args:
            edge_index: Graph edges [2, E]
            num_nodes: Number of nodes
            start_probs: Starting probability distribution [N]
            num_steps: Number of walk steps

        Returns:
            Final probability distribution [N]
        """
        device = edge_index.device

        # Build transition matrix
        row, col = edge_index
        deg = torch.zeros(num_nodes, device=device)
        deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))
        deg = deg.clamp(min=1)

        # Normalize start probabilities
        current = start_probs / start_probs.sum()

        for _ in range(num_steps):
            # Random walk step
            next_probs = torch.zeros(num_nodes, device=device)
            next_probs.scatter_add_(0, row, current[col] / deg[col])

            # Restart
            current = (1 - self.restart_prob) * next_probs + self.restart_prob * start_probs

        return current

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

        # Compute impact scores
        impact_scores = self.compute_impact_scores(node_features)

        # Use impact scores as starting distribution
        start_probs = F.softmax(impact_scores, dim=0)

        # Random walk with restart
        walk_scores = self.random_walk_with_restart(
            edge_index, num_nodes, start_probs, self.walk_length
        )

        # Combine scores
        combined_scores = impact_scores * walk_scores

        # Weighted pooling
        weights = F.softmax(combined_scores, dim=0).unsqueeze(-1)
        graph_emb = (encoded * weights).sum(dim=0)

        # Classify
        logits = self.classifier(graph_emb)
        predictions = F.softmax(logits, dim=-1)

        return {
            'logits': logits.unsqueeze(0),
            'predictions': predictions.unsqueeze(0),
            'impact_scores': impact_scores,
            'walk_scores': walk_scores
        }


def train_cloudranger(
    model: CloudRanger,
    train_loader,
    val_loader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """Train CloudRanger model."""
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

            loss = criterion(outputs['logits'], batch['labels'])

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
            torch.save(model.state_dict(), 'cloudranger_best.pt')

    return best_acc
