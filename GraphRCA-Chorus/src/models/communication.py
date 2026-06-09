"""
Choreographed Communication Protocol for GraphRCA-Chorus

This module implements the decentralized communication protocol that enables
agents to discover peers, exchange messages, and reach consensus without
centralized coordination.

Key components:
- Priority-based message throttling
- Edge-feature-enhanced attention for message passing
- Gated message acceptance mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import heapq
import time


@dataclass
class Message:
    """Message structure for agent communication."""
    sender_id: str
    receiver_id: str
    content: Dict[str, Any]
    confidence: float
    urgency: float
    timestamp: float = field(default_factory=time.time)
    priority: float = field(init=False)

    def __post_init__(self):
        self.priority = self.confidence * self.urgency

    def __lt__(self, other):
        # For priority queue - higher priority first
        return self.priority > other.priority


class MessageThrottler:
    """
    Priority-based throttling mechanism to prevent communication storms.

    Implements:
    p_i^send = min(1, (c_i · u_i) / (Σ_j c_j · u_j) · B)

    where c_i is confidence, u_i is urgency, and B is bandwidth budget.
    """

    def __init__(self, bandwidth_budget: float = 100.0):
        self.bandwidth_budget = bandwidth_budget
        self.pending_messages: Dict[str, List[Message]] = defaultdict(list)
        self.global_priority_sum = 0.0

    def register_message(self, message: Message) -> None:
        """Register a message for potential sending."""
        self.pending_messages[message.sender_id].append(message)
        self.global_priority_sum += message.priority

    def get_send_probability(self, agent_id: str) -> float:
        """
        Calculate probability that agent can send its messages.

        Args:
            agent_id: ID of the agent

        Returns:
            Send probability [0, 1]
        """
        if self.global_priority_sum == 0:
            return 1.0

        agent_priority = sum(
            m.priority for m in self.pending_messages[agent_id]
        )

        prob = min(
            1.0,
            (agent_priority / self.global_priority_sum) * self.bandwidth_budget
        )

        return prob

    def filter_messages(
        self,
        agent_id: str,
        max_messages: int = 10
    ) -> List[Message]:
        """
        Filter and return messages that can be sent based on throttling.

        Args:
            agent_id: ID of the sending agent
            max_messages: Maximum messages to return

        Returns:
            List of messages to send
        """
        messages = self.pending_messages[agent_id]

        if not messages:
            return []

        send_prob = self.get_send_probability(agent_id)

        # Sort by priority and select top messages
        sorted_msgs = sorted(messages, reverse=True)
        num_to_send = min(
            max_messages,
            int(len(sorted_msgs) * send_prob) + 1
        )

        selected = sorted_msgs[:num_to_send]

        # Remove selected from pending
        for msg in selected:
            self.global_priority_sum -= msg.priority
        self.pending_messages[agent_id] = sorted_msgs[num_to_send:]

        return selected

    def clear(self) -> None:
        """Clear all pending messages."""
        self.pending_messages.clear()
        self.global_priority_sum = 0.0


class MessageEncoder(nn.Module):
    """
    Encodes messages using transformer blocks with edge features.

    Implements:
    m_{i→j} = TransformerBlock([h_i; e_{ij}; h_j])
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Input projection (2 node embeddings + edge features)
        self.input_proj = nn.Linear(hidden_dim * 3, hidden_dim)

        # Transformer block
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        sender_emb: torch.Tensor,
        receiver_emb: torch.Tensor,
        edge_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode message from sender to receiver.

        Args:
            sender_emb: Sender node embedding [B, hidden_dim]
            receiver_emb: Receiver node embedding [B, hidden_dim]
            edge_emb: Edge embedding [B, hidden_dim]

        Returns:
            Encoded message [B, hidden_dim]
        """
        # Concatenate and project
        combined = torch.cat([sender_emb, edge_emb, receiver_emb], dim=-1)
        x = self.input_proj(combined)

        # Add sequence dimension for attention
        x = x.unsqueeze(1)  # [B, 1, hidden_dim]

        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # FFN
        x = self.norm2(x + self.ffn(x))

        return x.squeeze(1)


class MessageGate(nn.Module):
    """
    Gated message acceptance mechanism to filter irrelevant messages.

    Implements:
    w_{ij} = σ(W_gate^T [m_{i→j}; h_j] + b_gate)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        message_emb: torch.Tensor,
        receiver_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute gated message.

        Args:
            message_emb: Encoded message [B, hidden_dim]
            receiver_emb: Receiver embedding [B, hidden_dim]

        Returns:
            Tuple of (gated_message, gate_weight)
        """
        combined = torch.cat([message_emb, receiver_emb], dim=-1)
        gate_weight = self.gate(combined)

        gated_message = message_emb * gate_weight

        return gated_message, gate_weight


class ChoreographedProtocol(nn.Module):
    """
    Complete choreographed communication protocol.

    Manages:
    - Dynamic peer discovery based on graph proximity
    - Priority-based message throttling
    - Edge-enhanced message encoding
    - Gated message acceptance
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        bandwidth_budget: float = 100.0,
        dropout: float = 0.1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.bandwidth_budget = bandwidth_budget

        # Message components
        self.message_encoder = MessageEncoder(hidden_dim, num_heads, dropout)
        self.message_gate = MessageGate(hidden_dim)

        # Throttler
        self.throttler = MessageThrottler(bandwidth_budget)

        # Relevance scoring for peer discovery
        self.relevance_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Message aggregation
        self.message_aggregator = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

    def compute_relevance(
        self,
        agent_emb: torch.Tensor,
        peer_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute relevance score between agent and potential peer.

        Args:
            agent_emb: Agent embedding [hidden_dim]
            peer_emb: Peer embedding [hidden_dim]

        Returns:
            Relevance score (scalar)
        """
        combined = torch.cat([agent_emb, peer_emb], dim=-1)
        return self.relevance_scorer(combined).squeeze()

    def discover_peers(
        self,
        agent_id: str,
        agent_emb: torch.Tensor,
        all_agent_embs: Dict[str, torch.Tensor],
        graph_distances: Dict[str, int],
        top_k: int = 5
    ) -> List[str]:
        """
        Discover relevant peers based on graph proximity and embedding similarity.

        Args:
            agent_id: ID of the discovering agent
            agent_emb: Embedding of the agent
            all_agent_embs: Embeddings of all agents
            graph_distances: Graph distances to other agents
            top_k: Number of peers to discover

        Returns:
            List of peer agent IDs
        """
        scores = []

        for peer_id, peer_emb in all_agent_embs.items():
            if peer_id == agent_id:
                continue

            # Compute embedding relevance
            emb_score = self.compute_relevance(agent_emb, peer_emb)

            # Weight by graph proximity (closer = higher weight)
            distance = graph_distances.get(peer_id, float('inf'))
            proximity_weight = 1.0 / (1.0 + distance)

            final_score = emb_score * proximity_weight
            scores.append((peer_id, final_score.item()))

        # Sort by score and return top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return [peer_id for peer_id, _ in scores[:top_k]]

    def encode_and_gate_messages(
        self,
        sender_embs: torch.Tensor,
        receiver_embs: torch.Tensor,
        edge_embs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode messages and apply gating.

        Args:
            sender_embs: Sender embeddings [B, hidden_dim]
            receiver_embs: Receiver embeddings [B, hidden_dim]
            edge_embs: Edge embeddings [B, hidden_dim]

        Returns:
            Tuple of (gated_messages, gate_weights)
        """
        # Encode messages
        message_embs = self.message_encoder(
            sender_embs, receiver_embs, edge_embs
        )

        # Apply gating
        gated_messages, gate_weights = self.message_gate(
            message_embs, receiver_embs
        )

        return gated_messages, gate_weights

    def aggregate_messages(
        self,
        messages: List[torch.Tensor],
        receiver_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Aggregate multiple messages for a receiver.

        Args:
            messages: List of message tensors
            receiver_emb: Receiver embedding

        Returns:
            Aggregated message embedding
        """
        if not messages:
            return torch.zeros_like(receiver_emb)

        # Stack messages as sequence
        msg_seq = torch.stack(messages, dim=0).unsqueeze(0)

        # Use GRU to aggregate
        _, hidden = self.message_aggregator(
            msg_seq,
            receiver_emb.unsqueeze(0).unsqueeze(0)
        )

        return hidden.squeeze(0).squeeze(0)

    def forward(
        self,
        agent_states: Dict[str, torch.Tensor],
        edge_features: Dict[Tuple[str, str], torch.Tensor],
        adjacency: Dict[str, List[str]],
        confidences: Dict[str, float],
        urgencies: Dict[str, float]
    ) -> Dict[str, torch.Tensor]:
        """
        Execute one round of choreographed communication.

        Args:
            agent_states: Current state embeddings for each agent
            edge_features: Edge embeddings for agent pairs
            adjacency: Agent connectivity
            confidences: Agent confidence scores
            urgencies: Agent urgency scores

        Returns:
            Updated agent states after message passing
        """
        # Clear throttler for new round
        self.throttler.clear()

        # Phase 1: Register all potential messages
        for sender_id, neighbors in adjacency.items():
            for receiver_id in neighbors:
                msg = Message(
                    sender_id=sender_id,
                    receiver_id=receiver_id,
                    content={},  # Content handled separately
                    confidence=confidences.get(sender_id, 0.5),
                    urgency=urgencies.get(sender_id, 0.5)
                )
                self.throttler.register_message(msg)

        # Phase 2: Filter and send messages
        received_messages: Dict[str, List[torch.Tensor]] = defaultdict(list)

        for sender_id in agent_states.keys():
            messages_to_send = self.throttler.filter_messages(sender_id)

            for msg in messages_to_send:
                sender_emb = agent_states[sender_id]
                receiver_emb = agent_states[msg.receiver_id]
                edge_key = (sender_id, msg.receiver_id)
                edge_emb = edge_features.get(
                    edge_key,
                    torch.zeros(self.hidden_dim, device=sender_emb.device)
                )

                # Encode and gate message
                gated_msg, _ = self.encode_and_gate_messages(
                    sender_emb.unsqueeze(0),
                    receiver_emb.unsqueeze(0),
                    edge_emb.unsqueeze(0)
                )

                received_messages[msg.receiver_id].append(gated_msg.squeeze(0))

        # Phase 3: Aggregate received messages and update states
        updated_states = {}

        for agent_id, agent_state in agent_states.items():
            if received_messages[agent_id]:
                aggregated = self.aggregate_messages(
                    received_messages[agent_id],
                    agent_state
                )
                # Residual update
                updated_states[agent_id] = agent_state + 0.5 * aggregated
            else:
                updated_states[agent_id] = agent_state

        return updated_states


class CommunicationManager:
    """
    High-level manager for choreographed agent communication.

    Coordinates the communication protocol across multiple rounds
    until convergence or maximum iterations.
    """

    def __init__(
        self,
        protocol: ChoreographedProtocol,
        max_rounds: int = 10,
        convergence_threshold: float = 0.01
    ):
        self.protocol = protocol
        self.max_rounds = max_rounds
        self.convergence_threshold = convergence_threshold

    def run_communication(
        self,
        initial_states: Dict[str, torch.Tensor],
        edge_features: Dict[Tuple[str, str], torch.Tensor],
        adjacency: Dict[str, List[str]],
        initial_confidences: Dict[str, float],
        initial_urgencies: Dict[str, float]
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        """
        Run communication until convergence.

        Args:
            initial_states: Initial agent embeddings
            edge_features: Edge embeddings between agents
            adjacency: Agent connectivity graph
            initial_confidences: Initial confidence scores
            initial_urgencies: Initial urgency scores

        Returns:
            Tuple of (final_states, num_rounds)
        """
        current_states = initial_states.copy()
        confidences = initial_confidences.copy()
        urgencies = initial_urgencies.copy()

        for round_num in range(self.max_rounds):
            # Run one communication round
            new_states = self.protocol(
                current_states,
                edge_features,
                adjacency,
                confidences,
                urgencies
            )

            # Check convergence
            max_change = 0.0
            for agent_id in current_states:
                change = (
                    new_states[agent_id] - current_states[agent_id]
                ).abs().max().item()
                max_change = max(max_change, change)

            current_states = new_states

            # Update urgencies based on state changes
            for agent_id in urgencies:
                change = (
                    new_states[agent_id] - initial_states[agent_id]
                ).abs().mean().item()
                urgencies[agent_id] = min(1.0, change * 2)

            if max_change < self.convergence_threshold:
                return current_states, round_num + 1

        return current_states, self.max_rounds
