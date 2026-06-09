"""
LogParser-RCA Baseline Model

LogParser-RCA uses log parsing and pattern analysis for
root cause identification in microservice systems.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import re


class LogParser:
    """
    Log template parser using drain algorithm principles.

    Extracts log templates from raw log messages.
    """

    def __init__(self, depth: int = 4, sim_threshold: float = 0.4):
        self.depth = depth
        self.sim_threshold = sim_threshold
        self.templates: List[str] = []
        self.template_counts: Dict[str, int] = {}

    def preprocess(self, log: str) -> List[str]:
        """Preprocess log message."""
        # Remove numbers and special characters
        log = re.sub(r'\d+', '<NUM>', log)
        log = re.sub(r'[a-f0-9]{8,}', '<HEX>', log)
        log = re.sub(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '<IP>', log)
        return log.split()

    def match_template(self, tokens: List[str]) -> Optional[int]:
        """Match tokens to existing template."""
        best_match = -1
        best_sim = 0.0

        for i, template in enumerate(self.templates):
            template_tokens = template.split()
            if len(template_tokens) != len(tokens):
                continue

            matches = sum(1 for t1, t2 in zip(tokens, template_tokens) if t1 == t2)
            sim = matches / len(tokens)

            if sim > best_sim and sim >= self.sim_threshold:
                best_sim = sim
                best_match = i

        return best_match if best_match >= 0 else None

    def add_log(self, log: str) -> int:
        """
        Add log and return template ID.

        Args:
            log: Raw log message

        Returns:
            Template ID
        """
        tokens = self.preprocess(log)

        match_id = self.match_template(tokens)

        if match_id is not None:
            self.template_counts[self.templates[match_id]] += 1
            return match_id
        else:
            template = ' '.join(tokens)
            self.templates.append(template)
            self.template_counts[template] = 1
            return len(self.templates) - 1


class LogPatternRCA(nn.Module):
    """
    LogParser-RCA: Log Pattern based Root Cause Analysis.

    Uses log pattern analysis and anomaly detection
    for root cause identification.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_components: int = 50,
        max_templates: int = 1000,
        vocab_size: int = 10000
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components

        # Template embedding
        self.template_embedding = nn.Embedding(max_templates, hidden_dim)

        # Word embedding for raw logs
        self.word_embedding = nn.Embedding(vocab_size, hidden_dim)

        # Log encoder (Transformer)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.log_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Sequence aggregator (for multiple logs)
        self.log_aggregator = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        # Pattern anomaly detector
        self.pattern_detector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Severity estimator
        self.severity_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_components)
        )

    def forward(
        self,
        log_token_ids: torch.Tensor,
        template_ids: torch.Tensor,
        log_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            log_token_ids: Tokenized log words [B, num_logs, seq_len]
            template_ids: Log template IDs [B, num_logs]
            log_mask: Mask for valid logs [B, num_logs]

        Returns:
            Dictionary with predictions
        """
        batch_size, num_logs, seq_len = log_token_ids.shape

        # Encode individual logs
        log_token_ids_flat = log_token_ids.view(-1, seq_len)
        word_emb = self.word_embedding(log_token_ids_flat)

        # Transformer encoding
        log_encoded = self.log_encoder(word_emb)
        log_emb = log_encoded.mean(dim=1)  # [B*num_logs, hidden_dim]
        log_emb = log_emb.view(batch_size, num_logs, -1)

        # Add template information
        template_emb = self.template_embedding(template_ids)
        combined_emb = log_emb + template_emb

        # Aggregate across logs
        agg_output, (h_n, _) = self.log_aggregator(combined_emb)
        log_summary = h_n.squeeze(0)  # [B, hidden_dim]

        # Detect pattern anomalies
        pattern_scores = self.pattern_detector(agg_output)

        # Estimate severity
        severity_scores = self.severity_estimator(agg_output)

        # Aggregate scores
        if log_mask is not None:
            mask = (~log_mask).unsqueeze(-1).float()
            max_pattern = (pattern_scores * mask).max(dim=1)[0]
            max_severity = (severity_scores * mask).max(dim=1)[0]
        else:
            max_pattern = pattern_scores.max(dim=1)[0]
            max_severity = severity_scores.max(dim=1)[0]

        # Classify
        combined = torch.cat([log_summary, max_pattern, max_severity], dim=-1)
        logits = self.classifier(combined)
        predictions = F.softmax(logits, dim=-1)

        return {
            'logits': logits,
            'predictions': predictions,
            'pattern_scores': pattern_scores,
            'severity_scores': severity_scores
        }


def train_logparserrca(
    model: LogPatternRCA,
    train_loader,
    val_loader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """Train LogParser-RCA model."""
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
                log_token_ids=batch['log_token_ids'],
                template_ids=batch['template_ids'],
                log_mask=batch.get('log_mask')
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
                    log_token_ids=batch['log_token_ids'],
                    template_ids=batch['template_ids'],
                    log_mask=batch.get('log_mask')
                )

                pred = outputs['predictions'].argmax(dim=-1)
                correct += (pred == batch['labels']).sum().item()
                total += batch['labels'].size(0)

        acc = correct / total
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'logparserrca_best.pt')

    return best_acc
