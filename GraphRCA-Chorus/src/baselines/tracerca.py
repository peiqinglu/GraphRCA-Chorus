"""
TraceRCA Baseline Model

TraceRCA focuses on distributed trace analysis for root cause
identification using trace pattern mining.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class TraceRCA(nn.Module):
    """
    TraceRCA: Trace-based Root Cause Analysis.

    Uses distributed trace patterns and latency analysis
    for root cause identification.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_components: int = 50,
        max_trace_length: int = 50
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.max_trace_length = max_trace_length

        # Span encoder
        self.span_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Trace sequence encoder (LSTM)
        self.trace_encoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # Latency anomaly detector
        self.latency_detector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # Error pattern detector
        self.error_detector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # Attention for trace spans
        self.span_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=4,
            batch_first=True
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_components)
        )

    def forward(
        self,
        trace_features: torch.Tensor,
        trace_mask: Optional[torch.Tensor] = None,
        latency_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            trace_features: Span features [B, T, hidden_dim]
            trace_mask: Mask for valid spans [B, T]
            latency_features: Optional latency information [B, T, 1]

        Returns:
            Dictionary with predictions
        """
        batch_size = trace_features.size(0)

        # Encode spans
        encoded_spans = self.span_encoder(trace_features)

        # Encode trace sequence
        trace_output, (h_n, c_n) = self.trace_encoder(encoded_spans)

        # Attention over spans
        attended, attention_weights = self.span_attention(
            trace_output, trace_output, trace_output,
            key_padding_mask=trace_mask if trace_mask is not None else None
        )

        # Pool trace representation
        if trace_mask is not None:
            mask_expanded = (~trace_mask).unsqueeze(-1).float()
            trace_emb = (attended * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            trace_emb = attended.mean(dim=1)

        # Detect latency anomalies
        latency_scores = self.latency_detector(trace_output)

        # Detect error patterns
        error_scores = self.error_detector(trace_output)

        # Aggregate anomaly indicators
        if trace_mask is not None:
            mask_expanded = (~trace_mask).unsqueeze(-1).float()
            max_latency = (latency_scores * mask_expanded).max(dim=1)[0]
            max_error = (error_scores * mask_expanded).max(dim=1)[0]
        else:
            max_latency = latency_scores.max(dim=1)[0]
            max_error = error_scores.max(dim=1)[0]

        # Combine for classification
        combined = torch.cat([trace_emb, max_latency, max_error], dim=-1)
        logits = self.classifier(combined)
        predictions = F.softmax(logits, dim=-1)

        return {
            'logits': logits,
            'predictions': predictions,
            'latency_scores': latency_scores,
            'error_scores': error_scores,
            'attention_weights': attention_weights
        }


def train_tracerca(
    model: TraceRCA,
    train_loader,
    val_loader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """Train TraceRCA model."""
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
                trace_features=batch['trace_features'],
                trace_mask=batch.get('trace_mask')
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
                    trace_features=batch['trace_features'],
                    trace_mask=batch.get('trace_mask')
                )

                pred = outputs['predictions'].argmax(dim=-1)
                correct += (pred == batch['labels']).sum().item()
                total += batch['labels'].size(0)

        acc = correct / total
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'tracerca_best.pt')

    return best_acc
