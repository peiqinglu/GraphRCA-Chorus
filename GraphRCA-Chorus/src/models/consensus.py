"""
Self-Organizing Consensus Mechanism for GraphRCA-Chorus

This module implements the decentralized consensus mechanism that emerges from
local interactions rather than global coordination.

Key components:
- Distributed optimization for belief alignment
- Adaptive weight adjustment based on historical reliability
- Convergence monitoring
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict


class LocalEvidenceLoss(nn.Module):
    """
    Computes local evidence loss for a node/agent.

    This represents L_local(h, o_i) in the consensus optimization:
    h_i^{(t+1)} = argmin_h [L_local(h, o_i) + Σ_{j∈N(i)} w_{ij} ||h - h_j^{(t)}||²]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        temperature: float = 1.0
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
        self.temperature = temperature

    def forward(
        self,
        state: torch.Tensor,
        observations: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute local evidence loss.

        Args:
            state: Agent state embedding [hidden_dim]
            observations: Local observations [num_obs, hidden_dim]
            labels: Optional ground truth labels [num_obs]

        Returns:
            Tuple of (loss, predicted_logits)
        """
        # Process observations with current state
        combined = state.unsqueeze(0) + observations
        logits = self.classifier(combined) / self.temperature

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        else:
            # Use entropy as unsupervised loss (prefer confident predictions)
            probs = F.softmax(logits, dim=-1)
            loss = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

        return loss, logits


class AdaptiveWeightManager:
    """
    Manages adaptive weights between agent pairs based on historical reliability.

    Implements:
    w_{ij}^{(t+1)} = w_{ij}^{(t)} + α (I[agree_{ij}^{(t)}] - w_{ij}^{(t)})

    This allows the system to learn which agent pairs should influence
    each other strongly.
    """

    def __init__(
        self,
        agent_ids: List[str],
        initial_weight: float = 0.5,
        update_rate: float = 0.1
    ):
        self.agent_ids = agent_ids
        self.update_rate = update_rate

        # Initialize weights
        self.weights: Dict[Tuple[str, str], float] = {}
        for i, agent_i in enumerate(agent_ids):
            for agent_j in agent_ids[i+1:]:
                self.weights[(agent_i, agent_j)] = initial_weight
                self.weights[(agent_j, agent_i)] = initial_weight

        # Track agreement history
        self.agreement_history: Dict[Tuple[str, str], List[bool]] = defaultdict(list)

    def get_weight(self, agent_i: str, agent_j: str) -> float:
        """Get current weight between two agents."""
        return self.weights.get((agent_i, agent_j), 0.0)

    def record_agreement(
        self,
        agent_i: str,
        agent_j: str,
        agreed: bool
    ) -> None:
        """Record whether two agents agreed on their predictions."""
        self.agreement_history[(agent_i, agent_j)].append(agreed)
        self.agreement_history[(agent_j, agent_i)].append(agreed)

    def update_weights(self) -> None:
        """
        Update all weights based on recent agreement history.

        Uses exponential moving average with update_rate alpha.
        """
        for (agent_i, agent_j), history in self.agreement_history.items():
            if not history:
                continue

            # Use most recent agreement indicator
            agreed = 1.0 if history[-1] else 0.0
            current_weight = self.weights[(agent_i, agent_j)]

            # Update: w = w + α(I[agree] - w)
            new_weight = current_weight + self.update_rate * (agreed - current_weight)
            self.weights[(agent_i, agent_j)] = new_weight

    def get_neighbor_weights(self, agent_id: str) -> Dict[str, float]:
        """Get weights to all neighbors for a given agent."""
        neighbor_weights = {}
        for (i, j), weight in self.weights.items():
            if i == agent_id:
                neighbor_weights[j] = weight
        return neighbor_weights

    def clear_history(self) -> None:
        """Clear agreement history (call after weight update)."""
        self.agreement_history.clear()


class ConsensusOptimizer(nn.Module):
    """
    Performs distributed optimization for consensus.

    Minimizes:
    h_i^{(t+1)} = argmin_h [L_local(h, o_i) + Σ_{j∈N(i)} w_{ij} ||h - h_j^{(t)}||²]

    Uses gradient descent for optimization.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        consensus_weight: float = 0.5,
        learning_rate: float = 0.01,
        num_inner_steps: int = 5
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.consensus_weight = consensus_weight
        self.learning_rate = learning_rate
        self.num_inner_steps = num_inner_steps

        self.local_loss = LocalEvidenceLoss(hidden_dim, num_classes)

    def optimize_state(
        self,
        current_state: torch.Tensor,
        observations: torch.Tensor,
        neighbor_states: Dict[str, torch.Tensor],
        neighbor_weights: Dict[str, float],
        labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Optimize agent state to minimize combined loss.

        Args:
            current_state: Current agent state [hidden_dim]
            observations: Local observations [num_obs, hidden_dim]
            neighbor_states: States of neighboring agents
            neighbor_weights: Weights to neighbors
            labels: Optional ground truth labels

        Returns:
            Optimized state [hidden_dim]
        """
        # Create optimizable state
        state = current_state.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([state], lr=self.learning_rate)

        for _ in range(self.num_inner_steps):
            optimizer.zero_grad()

            # Local evidence loss
            local_loss, _ = self.local_loss(state, observations, labels)

            # Consensus loss (agreement with neighbors)
            consensus_loss = torch.tensor(0.0, device=state.device)
            for neighbor_id, neighbor_state in neighbor_states.items():
                weight = neighbor_weights.get(neighbor_id, 0.5)
                diff = state - neighbor_state.detach()
                consensus_loss += weight * (diff ** 2).sum()

            # Combined loss
            total_loss = local_loss + self.consensus_weight * consensus_loss

            total_loss.backward()
            optimizer.step()

        return state.detach()


class SelfOrganizingConsensus(nn.Module):
    """
    Complete self-organizing consensus mechanism.

    Coordinates:
    - Distributed optimization
    - Adaptive weight management
    - Convergence detection
    - Agreement tracking
    """

    def __init__(
        self,
        agent_ids: List[str],
        hidden_dim: int,
        num_classes: int,
        consensus_weight: float = 0.5,
        weight_update_rate: float = 0.1,
        convergence_threshold: float = 0.01,
        max_iterations: int = 10
    ):
        super().__init__()

        self.agent_ids = agent_ids
        self.hidden_dim = hidden_dim
        self.convergence_threshold = convergence_threshold
        self.max_iterations = max_iterations

        # Components
        self.optimizer = ConsensusOptimizer(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            consensus_weight=consensus_weight
        )

        self.weight_manager = AdaptiveWeightManager(
            agent_ids=agent_ids,
            update_rate=weight_update_rate
        )

    def check_agreement(
        self,
        states: Dict[str, torch.Tensor],
        threshold: float = 0.1
    ) -> Dict[Tuple[str, str], bool]:
        """
        Check pairwise agreement between agents.

        Args:
            states: Current agent states
            threshold: Distance threshold for agreement

        Returns:
            Dictionary of (agent_i, agent_j) -> agreed pairs
        """
        agreements = {}

        agent_list = list(states.keys())
        for i, agent_i in enumerate(agent_list):
            for agent_j in agent_list[i+1:]:
                dist = torch.norm(states[agent_i] - states[agent_j]).item()
                agreed = dist < threshold
                agreements[(agent_i, agent_j)] = agreed
                agreements[(agent_j, agent_i)] = agreed

        return agreements

    def run_consensus(
        self,
        initial_states: Dict[str, torch.Tensor],
        observations: Dict[str, torch.Tensor],
        adjacency: Dict[str, List[str]],
        labels: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Run consensus mechanism until convergence.

        Args:
            initial_states: Initial agent states
            observations: Local observations for each agent
            adjacency: Agent connectivity
            labels: Optional ground truth for each agent

        Returns:
            Tuple of (final_states, convergence_info)
        """
        current_states = {k: v.clone() for k, v in initial_states.items()}
        history = []

        for iteration in range(self.max_iterations):
            new_states = {}

            # Each agent optimizes independently
            for agent_id in self.agent_ids:
                if agent_id not in current_states:
                    continue

                # Get neighbor states and weights
                neighbor_ids = adjacency.get(agent_id, [])
                neighbor_states = {
                    nid: current_states[nid]
                    for nid in neighbor_ids
                    if nid in current_states
                }
                neighbor_weights = self.weight_manager.get_neighbor_weights(agent_id)

                # Optimize
                agent_labels = labels.get(agent_id) if labels else None
                new_state = self.optimizer.optimize_state(
                    current_state=current_states[agent_id],
                    observations=observations.get(agent_id, torch.zeros(1, self.hidden_dim)),
                    neighbor_states=neighbor_states,
                    neighbor_weights=neighbor_weights,
                    labels=agent_labels
                )
                new_states[agent_id] = new_state

            # Check agreements
            agreements = self.check_agreement(new_states)
            for (agent_i, agent_j), agreed in agreements.items():
                self.weight_manager.record_agreement(agent_i, agent_j, agreed)

            # Update weights
            self.weight_manager.update_weights()
            self.weight_manager.clear_history()

            # Check convergence
            max_change = 0.0
            for agent_id in current_states:
                if agent_id in new_states:
                    change = torch.norm(
                        new_states[agent_id] - current_states[agent_id]
                    ).item()
                    max_change = max(max_change, change)

            history.append({
                'iteration': iteration,
                'max_change': max_change,
                'num_agreements': sum(agreements.values()) // 2
            })

            current_states = new_states

            if max_change < self.convergence_threshold:
                break

        info = {
            'converged': max_change < self.convergence_threshold,
            'iterations': iteration + 1,
            'final_max_change': max_change,
            'history': history,
            'final_weights': dict(self.weight_manager.weights)
        }

        return current_states, info

    def get_consensus_prediction(
        self,
        states: Dict[str, torch.Tensor],
        observations: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Get final consensus prediction from converged states.

        Returns:
            Tuple of (aggregated_logits, individual_logits)
        """
        all_logits = {}

        for agent_id, state in states.items():
            obs = observations.get(agent_id, torch.zeros(1, self.hidden_dim))
            _, logits = self.optimizer.local_loss(state, obs)
            all_logits[agent_id] = logits.mean(dim=0)

        # Aggregate logits weighted by reliability
        aggregated = torch.zeros_like(list(all_logits.values())[0])
        total_weight = 0.0

        for agent_id, logits in all_logits.items():
            # Use average weight to neighbors as reliability proxy
            weights = self.weight_manager.get_neighbor_weights(agent_id)
            reliability = np.mean(list(weights.values())) if weights else 0.5
            aggregated += reliability * logits
            total_weight += reliability

        aggregated /= (total_weight + 1e-8)

        return aggregated, all_logits


class ConsensusModule(nn.Module):
    """
    High-level consensus module integrating with the GraphRCA-Chorus system.
    """

    def __init__(
        self,
        num_agents: int,
        hidden_dim: int,
        num_components: int,
        config: Optional[Dict] = None
    ):
        super().__init__()

        if config is None:
            config = {}

        self.agent_ids = [f"agent_{i}" for i in range(num_agents)]

        self.consensus = SelfOrganizingConsensus(
            agent_ids=self.agent_ids,
            hidden_dim=hidden_dim,
            num_classes=num_components,
            consensus_weight=config.get('consensus_weight', 0.5),
            weight_update_rate=config.get('weight_update_rate', 0.1),
            convergence_threshold=config.get('convergence_threshold', 0.01),
            max_iterations=config.get('max_iterations', 10)
        )

        # State projection
        self.state_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        agent_embeddings: torch.Tensor,
        agent_observations: torch.Tensor,
        adjacency_matrix: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Run consensus and return predictions.

        Args:
            agent_embeddings: Agent state embeddings [num_agents, hidden_dim]
            agent_observations: Observations per agent [num_agents, num_obs, hidden_dim]
            adjacency_matrix: Agent connectivity [num_agents, num_agents]

        Returns:
            Tuple of (predictions, info)
        """
        # Project states
        states = self.state_proj(agent_embeddings)

        # Convert to dictionaries
        initial_states = {
            self.agent_ids[i]: states[i]
            for i in range(len(self.agent_ids))
        }
        observations = {
            self.agent_ids[i]: agent_observations[i]
            for i in range(len(self.agent_ids))
        }

        # Build adjacency
        adjacency = {}
        for i, agent_id in enumerate(self.agent_ids):
            neighbors = []
            for j, other_id in enumerate(self.agent_ids):
                if i != j and adjacency_matrix[i, j] > 0:
                    neighbors.append(other_id)
            adjacency[agent_id] = neighbors

        # Run consensus
        final_states, info = self.consensus.run_consensus(
            initial_states=initial_states,
            observations=observations,
            adjacency=adjacency
        )

        # Get prediction
        pred_logits, individual = self.consensus.get_consensus_prediction(
            final_states, observations
        )

        return pred_logits, info
