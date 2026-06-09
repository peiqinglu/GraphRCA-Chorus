"""
RCACopilot Baseline Model

RCACopilot uses GPT-4 as the backbone for root cause analysis
with retrieval-augmented generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Any
import json
import openai


class RCACopilot:
    """
    RCACopilot: LLM-based Root Cause Analysis using GPT-4.

    Uses retrieval-augmented generation with GPT-4 for
    root cause identification.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4",
        temperature: float = 0.7,
        max_tokens: int = 1024
    ):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.system_prompt = """You are an expert in microservice root cause analysis.
Given information about a system anomaly including:
- Service topology and dependencies
- Metrics anomalies
- Log patterns
- Trace information

Your task is to identify the most likely root cause service and explain your reasoning.

Respond in JSON format:
{
    "root_cause": "service_name",
    "confidence": 0.X,
    "reasoning": "explanation",
    "supporting_evidence": ["evidence1", "evidence2"],
    "recommendation": "suggested action"
}"""

    def format_context(
        self,
        services: List[Dict],
        anomalies: List[Dict],
        logs: List[str],
        traces: List[Dict]
    ) -> str:
        """Format context for LLM prompt."""
        context = []

        context.append("=== SERVICE TOPOLOGY ===")
        for svc in services:
            deps = ", ".join(svc.get('dependencies', []))
            context.append(f"- {svc['name']}: type={svc.get('type', 'unknown')}, dependencies=[{deps}]")

        context.append("\n=== ANOMALIES DETECTED ===")
        for anom in anomalies:
            context.append(f"- {anom['service']}: {anom['type']} (severity: {anom.get('severity', 'unknown')})")

        context.append("\n=== RECENT ERROR LOGS ===")
        for log in logs[:10]:  # Limit logs
            context.append(f"- {log}")

        context.append("\n=== TRACE ANALYSIS ===")
        for trace in traces[:5]:
            path = " -> ".join(trace.get('path', []))
            context.append(f"- Path: {path}, Latency: {trace.get('latency', 'N/A')}ms")

        return "\n".join(context)

    def analyze(
        self,
        services: List[Dict],
        anomalies: List[Dict],
        logs: List[str],
        traces: List[Dict]
    ) -> Dict[str, Any]:
        """
        Perform root cause analysis using GPT-4.

        Args:
            services: List of service information
            anomalies: Detected anomalies
            logs: Recent log entries
            traces: Trace information

        Returns:
            Analysis result dictionary
        """
        context = self.format_context(services, anomalies, logs, traces)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Analyze the following system state and identify the root cause:\n\n{context}"}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

            result_text = response.choices[0].message.content

            # Parse JSON response
            try:
                result = json.loads(result_text)
            except json.JSONDecodeError:
                # Try to extract JSON from response
                import re
                json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                else:
                    result = {"raw_response": result_text, "parse_error": True}

            return result

        except Exception as e:
            return {"error": str(e)}


class RCACopilotNeuralWrapper(nn.Module):
    """
    Neural network wrapper for RCACopilot for fair comparison.

    Since RCACopilot uses API calls, this wrapper provides
    a neural network version that can be trained on the same data.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_components: int = 50
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components

        # Encode different modalities
        self.metrics_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.log_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.trace_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.topology_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Cross-attention between modalities
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_components)
        )

    def forward(
        self,
        metrics_features: torch.Tensor,
        log_features: torch.Tensor,
        trace_features: torch.Tensor,
        topology_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            metrics_features: Metrics embeddings [B, hidden_dim]
            log_features: Log embeddings [B, hidden_dim]
            trace_features: Trace embeddings [B, hidden_dim]
            topology_features: Topology embeddings [B, hidden_dim]

        Returns:
            Dictionary with predictions
        """
        # Encode each modality
        metrics_emb = self.metrics_encoder(metrics_features)
        log_emb = self.log_encoder(log_features)
        trace_emb = self.trace_encoder(trace_features)
        topology_emb = self.topology_encoder(topology_features)

        # Stack for cross-attention
        all_embs = torch.stack([metrics_emb, log_emb, trace_emb, topology_emb], dim=1)

        # Cross-attention
        attended, _ = self.cross_attention(all_embs, all_embs, all_embs)

        # Flatten
        combined = attended.view(attended.size(0), -1)

        # Classify
        logits = self.classifier(combined)
        predictions = F.softmax(logits, dim=-1)

        return {
            'logits': logits,
            'predictions': predictions
        }


def train_rcacopilot(
    model: RCACopilotNeuralWrapper,
    train_loader,
    val_loader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """Train RCACopilot neural wrapper."""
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
                metrics_features=batch['metrics_features'],
                log_features=batch['log_features'],
                trace_features=batch['trace_features'],
                topology_features=batch['topology_features']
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
                    metrics_features=batch['metrics_features'],
                    log_features=batch['log_features'],
                    trace_features=batch['trace_features'],
                    topology_features=batch['topology_features']
                )

                pred = outputs['predictions'].argmax(dim=-1)
                correct += (pred == batch['labels']).sum().item()
                total += batch['labels'].size(0)

        acc = correct / total
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'rcacopilot_best.pt')

    return best_acc
