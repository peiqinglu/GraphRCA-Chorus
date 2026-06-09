"""
MicroRCA Baseline Model

MicroRCA is a traditional RCA approach that uses PageRank-based analysis
on service dependency graphs combined with anomaly detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import networkx as nx
from scipy.stats import zscore


class MicroRCA(nn.Module):
    """
    MicroRCA: Microservice Root Cause Analysis using PageRank.

    Uses personalized PageRank on service dependency graphs with
    anomaly scores as personalization vectors.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_components: int = 50,
        alpha: float = 0.85,
        anomaly_threshold: float = 2.0
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.alpha = alpha  # PageRank damping factor
        self.anomaly_threshold = anomaly_threshold

        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Anomaly scorer
        self.anomaly_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Final classifier
        self.classifier = nn.Linear(hidden_dim, num_components)

    def compute_anomaly_scores(
        self,
        node_features: torch.Tensor
    ) -> torch.Tensor:
        """Compute anomaly scores for each node."""
        encoded = self.encoder(node_features)
        scores = self.anomaly_scorer(encoded)
        return scores.squeeze(-1)

    def pagerank(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        personalization: Optional[torch.Tensor] = None,
        max_iter: int = 100,
        tol: float = 1e-6
    ) -> torch.Tensor:
        """
        Compute personalized PageRank.

        Args:
            edge_index: Graph edges [2, E]
            num_nodes: Number of nodes
            personalization: Personalization vector [N]
            max_iter: Maximum iterations
            tol: Convergence tolerance

        Returns:
            PageRank scores [N]
        """
        device = edge_index.device

        # Initialize
        if personalization is None:
            personalization = torch.ones(num_nodes, device=device) / num_nodes
        else:
            personalization = personalization / personalization.sum()

        # Build transition matrix
        row, col = edge_index
        deg = torch.zeros(num_nodes, device=device)
        deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))
        deg = deg.clamp(min=1)

        # Power iteration
        pr = personalization.clone()

        for _ in range(max_iter):
            pr_new = torch.zeros_like(pr)
            pr_new.scatter_add_(0, row, pr[col] / deg[col])
            pr_new = self.alpha * pr_new + (1 - self.alpha) * personalization

            if (pr_new - pr).abs().max() < tol:
                break

            pr = pr_new

        return pr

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

        # Compute anomaly scores
        anomaly_scores = self.compute_anomaly_scores(node_features)

        # Use anomaly scores as personalization for PageRank
        personalization = F.softmax(anomaly_scores, dim=0)

        # Compute PageRank
        pr_scores = self.pagerank(edge_index, num_nodes, personalization)

        # Combine scores
        combined_scores = anomaly_scores * pr_scores

        # Encode for classification
        encoded = self.encoder(node_features)

        # Weighted pooling by combined scores
        weights = F.softmax(combined_scores, dim=0).unsqueeze(-1)
        graph_emb = (encoded * weights).sum(dim=0)

        # Classify
        logits = self.classifier(graph_emb)
        predictions = F.softmax(logits, dim=-1)

        return {
            'logits': logits.unsqueeze(0),
            'predictions': predictions.unsqueeze(0),
            'anomaly_scores': anomaly_scores,
            'pagerank_scores': pr_scores
        }


def train_microrca(
    model: MicroRCA,
    train_loader,
    val_loader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """Train MicroRCA model."""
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
                edge_index=batch['edge_index'],
                batch=batch.get('batch')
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
            torch.save(model.state_dict(), 'microrca_best.pt')

    return best_acc
