"""
GRU-based Iterative Refinement for GraphRCA-Chorus

This module implements the iterative hypothesis refinement mechanism
using Gated Recurrent Units with modified forget gates.

Key components:
- Standard GRU with minimum retention threshold
- Hypothesis memory across reasoning steps
- Context aggregation from multiple sources
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class ModifiedGRUCell(nn.Module):
    """
    GRU Cell with minimum retention threshold.

    Implements modified forget gate:
    z_t' = max(z_t, ε · 1)

    where ε = 0.1 ensures critical information persists
    even under conflicting observations.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        min_retention: float = 0.1
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.min_retention = min_retention

        # Reset gate parameters
        self.W_r = nn.Linear(input_size + hidden_size, hidden_size)

        # Update gate parameters
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)

        # New hidden state parameters
        self.W_h = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor
    ) -> torch.Tensor:
        """
        GRU forward pass with minimum retention.

        Args:
            x: Input tensor [batch, input_size]
            h: Previous hidden state [batch, hidden_size]

        Returns:
            New hidden state [batch, hidden_size]
        """
        combined = torch.cat([x, h], dim=-1)

        # Reset gate: r_t = σ(W_r [h_{t-1}; x_t] + b_r)
        r = torch.sigmoid(self.W_r(combined))

        # Update gate: z_t = σ(W_z [h_{t-1}; x_t] + b_z)
        z = torch.sigmoid(self.W_z(combined))

        # Apply minimum retention threshold: z_t' = max(z_t, ε)
        z = torch.max(z, torch.full_like(z, self.min_retention))

        # Candidate hidden state: h̃_t = tanh(W_h [r_t ⊙ h_{t-1}; x_t] + b_h)
        combined_reset = torch.cat([r * h, x], dim=-1)
        h_tilde = torch.tanh(self.W_h(combined_reset))

        # New hidden state: h_t = (1 - z_t') ⊙ h_{t-1} + z_t' ⊙ h̃_t
        h_new = (1 - z) * h + z * h_tilde

        return h_new


class IterativeRefinementGRU(nn.Module):
    """
    Multi-layer GRU for iterative hypothesis refinement.

    Maintains memory across reasoning steps to accumulate
    evidence and refine root cause hypotheses.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        min_retention: float = 0.1
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Linear(input_size, hidden_size)

        # GRU layers with modified forget gate
        self.gru_layers = nn.ModuleList()
        for i in range(num_layers):
            self.gru_layers.append(
                ModifiedGRUCell(
                    input_size=hidden_size,
                    hidden_size=hidden_size,
                    min_retention=min_retention
                )
            )

        # Layer normalization between layers
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(num_layers)
        ])

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Output projection
        self.output_proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through all GRU layers.

        Args:
            x: Input tensor [batch, input_size]
            hidden: List of hidden states for each layer

        Returns:
            Tuple of (output, new_hidden_states)
        """
        batch_size = x.size(0)

        # Initialize hidden states if not provided
        if hidden is None:
            hidden = [
                torch.zeros(batch_size, self.hidden_size, device=x.device)
                for _ in range(self.num_layers)
            ]

        # Project input
        h = self.input_proj(x)

        # Pass through GRU layers
        new_hidden = []
        for i, (gru, norm) in enumerate(zip(self.gru_layers, self.layer_norms)):
            h = gru(h, hidden[i])
            h = norm(h)
            h = self.dropout(h)
            new_hidden.append(h)

        # Output projection
        output = self.output_proj(h)

        return output, new_hidden


class HypothesisRefiner(nn.Module):
    """
    Refines root cause hypotheses through iterative reasoning.

    Integrates:
    - Evidence from multiple sources (metrics, logs, traces)
    - Historical hypothesis states
    - Agent beliefs
    """

    def __init__(
        self,
        hidden_dim: int,
        num_components: int,
        num_refinement_steps: int = 5,
        min_retention: float = 0.1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.num_refinement_steps = num_refinement_steps

        # Evidence encoder
        self.evidence_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Iterative refinement GRU
        self.refiner = IterativeRefinementGRU(
            input_size=hidden_dim * 2,  # evidence + hypothesis
            hidden_size=hidden_dim,
            num_layers=2,
            min_retention=min_retention
        )

        # Hypothesis scorer
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_components)
        )

        # Confidence estimator
        self.confidence = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        evidence: torch.Tensor,
        initial_hypothesis: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Refine hypothesis through multiple steps.

        Args:
            evidence: Evidence tensor [batch, hidden_dim]
            initial_hypothesis: Optional starting hypothesis [batch, hidden_dim]

        Returns:
            Tuple of (final_scores, confidence, hypothesis_history)
        """
        batch_size = evidence.size(0)

        # Encode evidence
        evidence_encoded = self.evidence_encoder(evidence)

        # Initialize hypothesis
        if initial_hypothesis is None:
            hypothesis = torch.zeros(
                batch_size, self.hidden_dim, device=evidence.device
            )
        else:
            hypothesis = initial_hypothesis

        # Hidden states for GRU
        hidden = None

        # Track hypothesis history
        hypothesis_history = [hypothesis]

        # Iterative refinement
        for step in range(self.num_refinement_steps):
            # Combine evidence and current hypothesis
            combined = torch.cat([evidence_encoded, hypothesis], dim=-1)

            # Refine through GRU
            hypothesis, hidden = self.refiner(combined, hidden)

            hypothesis_history.append(hypothesis)

        # Score components based on final hypothesis
        scores = self.scorer(hypothesis)
        scores = F.softmax(scores, dim=-1)

        # Estimate confidence
        confidence = self.confidence(hypothesis)

        return scores, confidence, hypothesis_history


class MultiSourceRefiner(nn.Module):
    """
    Refines hypotheses using evidence from multiple sources.

    Aggregates information from:
    - Metrics analysis
    - Log analysis
    - Trace analysis
    - Graph topology
    """

    def __init__(
        self,
        hidden_dim: int,
        num_components: int,
        num_sources: int = 4,
        num_refinement_steps: int = 5
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_sources = num_sources

        # Source-specific encoders
        self.source_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
            for _ in range(num_sources)
        ])

        # Attention for source aggregation
        self.source_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True
        )

        # Hypothesis refiner
        self.refiner = HypothesisRefiner(
            hidden_dim=hidden_dim,
            num_components=num_components,
            num_refinement_steps=num_refinement_steps
        )

    def aggregate_sources(
        self,
        source_evidences: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Aggregate evidence from multiple sources using attention.

        Args:
            source_evidences: List of evidence tensors [batch, hidden_dim]

        Returns:
            Aggregated evidence [batch, hidden_dim]
        """
        # Encode each source
        encoded = []
        for i, (encoder, evidence) in enumerate(
            zip(self.source_encoders, source_evidences)
        ):
            encoded.append(encoder(evidence))

        # Stack for attention
        stacked = torch.stack(encoded, dim=1)  # [batch, num_sources, hidden_dim]

        # Self-attention across sources
        attended, _ = self.source_attention(stacked, stacked, stacked)

        # Mean pooling
        aggregated = attended.mean(dim=1)

        return aggregated

    def forward(
        self,
        metrics_evidence: torch.Tensor,
        log_evidence: torch.Tensor,
        trace_evidence: torch.Tensor,
        topology_evidence: torch.Tensor,
        initial_hypothesis: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Refine hypothesis using multi-source evidence.

        Args:
            metrics_evidence: Evidence from metrics [batch, hidden_dim]
            log_evidence: Evidence from logs [batch, hidden_dim]
            trace_evidence: Evidence from traces [batch, hidden_dim]
            topology_evidence: Evidence from topology [batch, hidden_dim]
            initial_hypothesis: Optional starting hypothesis

        Returns:
            Tuple of (scores, confidence, hypothesis_history)
        """
        # Aggregate evidence
        evidence = self.aggregate_sources([
            metrics_evidence,
            log_evidence,
            trace_evidence,
            topology_evidence
        ])

        # Refine hypothesis
        scores, confidence, history = self.refiner(
            evidence, initial_hypothesis
        )

        return scores, confidence, history


class RefinementTrainer:
    """
    Trainer for the iterative refinement module.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module = nn.CrossEntropyLoss()
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion

    def train_step(
        self,
        evidence: torch.Tensor,
        labels: torch.Tensor
    ) -> Dict[str, float]:
        """
        Perform one training step.

        Args:
            evidence: Evidence tensor [batch, hidden_dim]
            labels: Ground truth labels [batch]

        Returns:
            Dictionary of loss values
        """
        self.model.train()
        self.optimizer.zero_grad()

        scores, confidence, _ = self.model(evidence)

        # Classification loss
        cls_loss = self.criterion(scores, labels)

        # Confidence calibration loss (higher confidence for correct predictions)
        predictions = scores.argmax(dim=-1)
        correct = (predictions == labels).float()
        conf_loss = F.binary_cross_entropy(confidence.squeeze(), correct)

        # Total loss
        loss = cls_loss + 0.1 * conf_loss

        loss.backward()
        self.optimizer.step()

        return {
            'total_loss': loss.item(),
            'classification_loss': cls_loss.item(),
            'confidence_loss': conf_loss.item()
        }
