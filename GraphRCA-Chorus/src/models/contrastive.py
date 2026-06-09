"""
Contrastive Learning Objective for GraphRCA-Chorus

This module implements graph-aware contrastive learning for distinguishing
between normal and anomalous system states.

Key components:
- Graph-aware contrastive loss with InfoNCE
- Semantic-preserving graph augmentations
- Positive pair construction through controlled variations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import random
import numpy as np


class SemanticPreservingAugmentation(nn.Module):
    """
    Graph augmentation that preserves critical structural properties.

    Unlike random edge dropping which destroys causal relationships,
    this augmentation modifies node features while maintaining topology.

    Implements:
    z_i^+ = Encode(GraphAugment(G_i, S_i))

    where S_i is the set of semantic constraints to preserve.
    """

    def __init__(
        self,
        hidden_dim: int,
        noise_std: float = 0.1,
        dropout_rate: float = 0.1,
        preserve_topology: bool = True
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.noise_std = noise_std
        self.dropout_rate = dropout_rate
        self.preserve_topology = preserve_topology

        # Learnable augmentation transformation
        self.augment_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Feature masking layer
        self.mask_layer = nn.Linear(hidden_dim, hidden_dim)

    def augment_features(
        self,
        node_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Augment node features while preserving semantics.

        Args:
            node_features: Node feature matrix [N, hidden_dim]
            mask: Optional mask for selective augmentation [N]

        Returns:
            Augmented features [N, hidden_dim]
        """
        # Apply learnable transformation
        transformed = self.augment_transform(node_features)

        # Add Gaussian noise
        if self.training:
            noise = torch.randn_like(transformed) * self.noise_std
            transformed = transformed + noise

        # Feature dropout (random feature masking)
        if self.training and self.dropout_rate > 0:
            dropout_mask = torch.rand_like(transformed) > self.dropout_rate
            transformed = transformed * dropout_mask.float()

        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(-1).float()
            augmented = mask * transformed + (1 - mask) * node_features
        else:
            augmented = transformed

        return augmented

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        important_nodes: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform semantic-preserving augmentation.

        Args:
            node_features: Node features [N, hidden_dim]
            edge_index: Graph connectivity [2, E]
            important_nodes: Nodes to preserve (not augment heavily) [K]

        Returns:
            Tuple of (augmented_features, edge_index)
        """
        # Create augmentation mask (less augmentation for important nodes)
        augment_mask = torch.ones(node_features.size(0), device=node_features.device)

        if important_nodes is not None:
            augment_mask[important_nodes] = 0.5  # Reduce augmentation strength

        augmented = self.augment_features(node_features, augment_mask)

        # Edge index unchanged (topology preserved)
        return augmented, edge_index


class GraphContrastiveEncoder(nn.Module):
    """
    Encoder for contrastive learning on graphs.

    Creates embeddings z_i for contrastive loss computation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2
    ):
        super().__init__()

        self.layers = nn.ModuleList()

        # First layer
        self.layers.append(
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        )

        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.LayerNorm(hidden_dim)
                )
            )

        # Output layer
        self.layers.append(nn.Linear(hidden_dim, output_dim))

        # Graph pooling
        self.pool = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.Tanh(),
            nn.Linear(output_dim, 1)
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode graph to embedding.

        Args:
            node_features: Node features [N, input_dim]
            edge_index: Graph connectivity [2, E]
            batch: Batch indices [N]

        Returns:
            Graph embedding [B, output_dim] or [1, output_dim]
        """
        h = node_features

        for layer in self.layers:
            h = layer(h)

        # Graph-level pooling via attention
        attn_weights = self.pool(h)
        attn_weights = F.softmax(attn_weights, dim=0)

        if batch is None:
            # Single graph
            embedding = (h * attn_weights).sum(dim=0, keepdim=True)
        else:
            # Batched graphs
            from torch_geometric.nn import global_add_pool
            embedding = global_add_pool(h * attn_weights, batch)

        return embedding


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss for graph representations.

    Implements:
    L_contrast = -log(exp(sim(z_i, z_i^+)/τ) / Σ_j exp(sim(z_i, z_j)/τ))

    where (z_i, z_i^+) are positive pairs from augmentation.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        normalize: bool = True
    ):
        super().__init__()

        self.temperature = temperature
        self.normalize = normalize

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            z1: First set of embeddings [B, D]
            z2: Second set of embeddings (augmented) [B, D]

        Returns:
            Contrastive loss scalar
        """
        batch_size = z1.size(0)

        if self.normalize:
            z1 = F.normalize(z1, dim=-1)
            z2 = F.normalize(z2, dim=-1)

        # Compute similarity matrix
        # sim(z1_i, z2_j) for all pairs
        sim_matrix = torch.mm(z1, z2.T) / self.temperature  # [B, B]

        # Positive pairs are on diagonal
        # Negative pairs are off-diagonal
        labels = torch.arange(batch_size, device=z1.device)

        # Cross entropy loss (treats problem as B-way classification)
        # For each z1_i, correct class is i (matching z2_i)
        loss = F.cross_entropy(sim_matrix, labels)

        return loss


class GraphContrastiveLoss(nn.Module):
    """
    Complete graph-aware contrastive loss module.

    Combines:
    - Semantic-preserving augmentation
    - Graph encoding
    - InfoNCE loss computation
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        temperature: float = 0.07,
        augmentation_strength: float = 0.1
    ):
        super().__init__()

        self.encoder = GraphContrastiveEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim
        )

        self.augmentation = SemanticPreservingAugmentation(
            hidden_dim=input_dim,
            noise_std=augmentation_strength
        )

        self.loss_fn = InfoNCELoss(temperature=temperature)

        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        important_nodes: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute contrastive loss.

        Args:
            node_features: Node features [N, input_dim]
            edge_index: Graph connectivity [2, E]
            batch: Batch indices [N]
            important_nodes: Nodes to preserve during augmentation

        Returns:
            Tuple of (loss, original_embedding, augmented_embedding)
        """
        # Original encoding
        z1 = self.encoder(node_features, edge_index, batch)
        z1_proj = self.projection(z1)

        # Augmented encoding
        aug_features, aug_edges = self.augmentation(
            node_features, edge_index, important_nodes
        )
        z2 = self.encoder(aug_features, aug_edges, batch)
        z2_proj = self.projection(z2)

        # Compute loss
        loss = self.loss_fn(z1_proj, z2_proj)

        return loss, z1, z2


class AnomalyContrastiveLearner(nn.Module):
    """
    Contrastive learning specifically designed for anomaly detection.

    Uses normal states as anchors and learns to separate them from
    anomalous states in the embedding space.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        temperature: float = 0.07,
        margin: float = 1.0
    ):
        super().__init__()

        self.encoder = GraphContrastiveEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim
        )

        self.projection = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )

        self.temperature = temperature
        self.margin = margin

    def compute_triplet_loss(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute triplet margin loss.

        Args:
            anchor: Anchor embeddings (normal state) [B, D]
            positive: Positive embeddings (normal state variants) [B, D]
            negative: Negative embeddings (anomalous states) [B, D]

        Returns:
            Triplet loss
        """
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)
        negative = F.normalize(negative, dim=-1)

        pos_dist = (anchor - positive).pow(2).sum(dim=-1)
        neg_dist = (anchor - negative).pow(2).sum(dim=-1)

        loss = F.relu(pos_dist - neg_dist + self.margin)

        return loss.mean()

    def forward(
        self,
        normal_features: torch.Tensor,
        normal_edge_index: torch.Tensor,
        anomaly_features: torch.Tensor,
        anomaly_edge_index: torch.Tensor,
        batch_normal: Optional[torch.Tensor] = None,
        batch_anomaly: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute anomaly-aware contrastive loss.

        Args:
            normal_features: Normal state node features
            normal_edge_index: Normal state edges
            anomaly_features: Anomalous state node features
            anomaly_edge_index: Anomalous state edges
            batch_normal: Batch indices for normal states
            batch_anomaly: Batch indices for anomalous states

        Returns:
            Tuple of (loss, normal_embeddings, anomaly_embeddings)
        """
        # Encode normal states
        z_normal = self.encoder(normal_features, normal_edge_index, batch_normal)
        z_normal_proj = self.projection(z_normal)

        # Encode anomalous states
        z_anomaly = self.encoder(anomaly_features, anomaly_edge_index, batch_anomaly)
        z_anomaly_proj = self.projection(z_anomaly)

        # Create positive pairs from normal states (simple perturbation)
        noise = torch.randn_like(normal_features) * 0.05
        z_positive = self.encoder(
            normal_features + noise, normal_edge_index, batch_normal
        )
        z_positive_proj = self.projection(z_positive)

        # Compute loss
        loss = self.compute_triplet_loss(
            anchor=z_normal_proj,
            positive=z_positive_proj,
            negative=z_anomaly_proj
        )

        return loss, z_normal, z_anomaly


class ContrastiveTrainer:
    """
    Trainer for contrastive learning components.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

    def train_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Perform one training step.

        Args:
            batch: Dictionary containing:
                - node_features: [N, D]
                - edge_index: [2, E]
                - batch: [N] (optional)

        Returns:
            Dictionary of loss values
        """
        self.model.train()
        self.optimizer.zero_grad()

        loss, z1, z2 = self.model(
            node_features=batch['node_features'],
            edge_index=batch['edge_index'],
            batch=batch.get('batch')
        )

        loss.backward()
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        return {'contrastive_loss': loss.item()}

    @torch.no_grad()
    def get_embeddings(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get embeddings without augmentation."""
        self.model.eval()
        z = self.model.encoder(node_features, edge_index, batch)
        return z
