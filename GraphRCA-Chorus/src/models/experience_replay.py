"""
Priority-Based Experience Replay for GraphRCA-Chorus

This module implements distributed priority queues for experience replay
with collaborative prioritization across agents.

Key components:
- Distributed priority queue with TD-error based prioritization
- Neighbor relevance scoring for collaborative replay
- Importance sampling for bias correction
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import random
from collections import deque
import heapq


@dataclass
class Experience:
    """Experience tuple for replay."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    agent_id: str
    td_error: float = 0.0
    relevance_scores: Dict[str, float] = field(default_factory=dict)
    priority: float = field(init=False)

    def __post_init__(self):
        self.compute_priority()

    def compute_priority(self, epsilon: float = 0.01):
        """
        Compute priority based on TD-error and relevance.

        p_i = |δ_i| + ε + Σ_{j∈N(i)} α_{ij} · relevance(e_i, e_j)
        """
        relevance_sum = sum(self.relevance_scores.values())
        self.priority = abs(self.td_error) + epsilon + relevance_sum


class SumTree:
    """
    Sum tree data structure for efficient priority-based sampling.

    Allows O(log n) priority updates and sampling.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write_idx = 0
        self.n_entries = 0

    @property
    def total(self) -> float:
        """Total priority sum."""
        return self.tree[0]

    def add(self, priority: float, data: Experience) -> None:
        """Add experience with priority."""
        idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self.update(idx, priority)

        self.write_idx = (self.write_idx + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, priority: float) -> None:
        """Update priority at index."""
        change = priority - self.tree[idx]
        self.tree[idx] = priority

        # Propagate change up the tree
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def get(self, s: float) -> Tuple[int, float, Experience]:
        """
        Get experience by cumulative priority value.

        Args:
            s: Target cumulative priority

        Returns:
            Tuple of (tree_idx, priority, experience)
        """
        idx = 0

        while True:
            left = 2 * idx + 1
            right = left + 1

            if left >= len(self.tree):
                break

            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right

        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay buffer for a single agent.

    Implements:
    P(i) = p_i^α / Σ_k p_k^α

    with importance sampling weights:
    w_i = (1 / (N · P(i)))^β
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_annealing_steps: int = 100000,
        epsilon: float = 0.01
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_annealing_steps = beta_annealing_steps
        self.epsilon = epsilon

        self.tree = SumTree(capacity)
        self.max_priority = 1.0
        self.step = 0

    @property
    def beta(self) -> float:
        """Current beta value for importance sampling."""
        progress = min(1.0, self.step / self.beta_annealing_steps)
        return self.beta_start + progress * (self.beta_end - self.beta_start)

    def add(self, experience: Experience) -> None:
        """Add experience to buffer."""
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, experience)

    def sample(
        self,
        batch_size: int
    ) -> Tuple[List[Experience], np.ndarray, np.ndarray]:
        """
        Sample batch with importance sampling weights.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            Tuple of (experiences, indices, weights)
        """
        experiences = []
        indices = []
        priorities = []

        segment = self.tree.total / batch_size

        for i in range(batch_size):
            # Sample from segment
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)

            idx, priority, experience = self.tree.get(s)

            experiences.append(experience)
            indices.append(idx)
            priorities.append(priority)

        # Compute importance sampling weights
        priorities = np.array(priorities)
        probs = priorities / self.tree.total
        weights = (self.tree.n_entries * probs) ** (-self.beta)
        weights = weights / weights.max()

        self.step += 1

        return experiences, np.array(indices), weights

    def update_priorities(
        self,
        indices: np.ndarray,
        td_errors: np.ndarray
    ) -> None:
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            priority = (abs(td_error) + self.epsilon) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self) -> int:
        return self.tree.n_entries


class RelevanceCalculator(nn.Module):
    """
    Calculates relevance between experiences for collaborative prioritization.

    relevance(e_i, e_j) captures how much experience j can benefit agent i.
    """

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.relevance_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        state_i: torch.Tensor,
        state_j: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute relevance between two experiences.

        Args:
            state_i: State from experience i [batch, state_dim]
            state_j: State from experience j [batch, state_dim]

        Returns:
            Relevance scores [batch, 1]
        """
        emb_i = self.encoder(state_i)
        emb_j = self.encoder(state_j)
        combined = torch.cat([emb_i, emb_j], dim=-1)
        return self.relevance_net(combined)


class DistributedReplaySystem:
    """
    Distributed experience replay system for multi-agent learning.

    Each agent maintains local experiences with globally coordinated priorities
    based on collaborative relevance scoring.
    """

    def __init__(
        self,
        agent_ids: List[str],
        capacity_per_agent: int,
        state_dim: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        relevance_weight: float = 0.3
    ):
        self.agent_ids = agent_ids
        self.relevance_weight = relevance_weight

        # Create buffer for each agent
        self.buffers: Dict[str, PrioritizedReplayBuffer] = {
            agent_id: PrioritizedReplayBuffer(
                capacity=capacity_per_agent,
                alpha=alpha,
                beta_start=beta_start
            )
            for agent_id in agent_ids
        }

        # Agent connectivity
        self.neighbors: Dict[str, List[str]] = {
            agent_id: [] for agent_id in agent_ids
        }

        # Relevance calculator
        self.relevance_calc = RelevanceCalculator(state_dim)

    def set_neighbors(self, agent_id: str, neighbors: List[str]) -> None:
        """Set neighbors for an agent."""
        self.neighbors[agent_id] = neighbors

    def add_experience(
        self,
        agent_id: str,
        experience: Experience
    ) -> None:
        """
        Add experience with collaborative priority computation.

        Args:
            agent_id: Agent that collected the experience
            experience: Experience to add
        """
        # Compute relevance to neighbors
        state_tensor = torch.tensor(
            experience.state, dtype=torch.float32
        ).unsqueeze(0)

        for neighbor_id in self.neighbors[agent_id]:
            neighbor_buffer = self.buffers[neighbor_id]

            if len(neighbor_buffer) > 0:
                # Sample random experience from neighbor
                neighbor_exp, _, _ = neighbor_buffer.sample(1)
                neighbor_state = torch.tensor(
                    neighbor_exp[0].state, dtype=torch.float32
                ).unsqueeze(0)

                with torch.no_grad():
                    relevance = self.relevance_calc(
                        state_tensor, neighbor_state
                    ).item()

                experience.relevance_scores[neighbor_id] = (
                    self.relevance_weight * relevance
                )

        # Recompute priority
        experience.compute_priority()

        # Add to buffer
        self.buffers[agent_id].add(experience)

    def sample(
        self,
        agent_id: str,
        batch_size: int,
        include_neighbor_samples: bool = True
    ) -> Tuple[List[Experience], np.ndarray, np.ndarray]:
        """
        Sample experiences for an agent.

        Args:
            agent_id: Agent to sample for
            batch_size: Number of experiences
            include_neighbor_samples: Whether to include neighbor experiences

        Returns:
            Tuple of (experiences, indices, weights)
        """
        local_batch_size = batch_size

        if include_neighbor_samples and self.neighbors[agent_id]:
            # Reserve some slots for neighbor samples
            local_batch_size = int(batch_size * 0.7)
            neighbor_batch_size = batch_size - local_batch_size

        # Sample from local buffer
        experiences, indices, weights = self.buffers[agent_id].sample(
            local_batch_size
        )

        if include_neighbor_samples and self.neighbors[agent_id]:
            # Sample from each neighbor
            samples_per_neighbor = neighbor_batch_size // len(self.neighbors[agent_id])

            for neighbor_id in self.neighbors[agent_id]:
                if len(self.buffers[neighbor_id]) >= samples_per_neighbor:
                    n_exp, n_idx, n_weights = self.buffers[neighbor_id].sample(
                        samples_per_neighbor
                    )
                    experiences.extend(n_exp)
                    # Adjust indices for neighbor experiences (mark as external)
                    indices = np.concatenate([
                        indices,
                        -1 * np.ones(len(n_exp))  # Negative indices = external
                    ])
                    weights = np.concatenate([weights, n_weights])

        return experiences, indices, weights

    def update_priorities(
        self,
        agent_id: str,
        indices: np.ndarray,
        td_errors: np.ndarray
    ) -> None:
        """Update priorities for sampled experiences."""
        # Only update local experiences (positive indices)
        local_mask = indices >= 0
        local_indices = indices[local_mask].astype(int)
        local_td_errors = td_errors[local_mask]

        self.buffers[agent_id].update_priorities(local_indices, local_td_errors)


class ExperienceReplayTrainer:
    """
    Trainer that uses priority-based experience replay.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        replay_system: DistributedReplaySystem,
        batch_size: int = 32,
        gamma: float = 0.99,
        target_update_freq: int = 100
    ):
        self.model = model
        self.optimizer = optimizer
        self.replay_system = replay_system
        self.batch_size = batch_size
        self.gamma = gamma
        self.target_update_freq = target_update_freq

        # Target network
        self.target_model = type(model)(**model.config)
        self.target_model.load_state_dict(model.state_dict())
        self.target_model.eval()

        self.step = 0

    def train_step(self, agent_id: str) -> Dict[str, float]:
        """
        Perform one training step using prioritized replay.

        Args:
            agent_id: Agent to train

        Returns:
            Dictionary of loss values
        """
        if len(self.replay_system.buffers[agent_id]) < self.batch_size:
            return {}

        # Sample batch
        experiences, indices, weights = self.replay_system.sample(
            agent_id, self.batch_size
        )

        # Convert to tensors
        states = torch.tensor(
            np.array([e.state for e in experiences]),
            dtype=torch.float32
        )
        actions = torch.tensor(
            [e.action for e in experiences],
            dtype=torch.long
        )
        rewards = torch.tensor(
            [e.reward for e in experiences],
            dtype=torch.float32
        )
        next_states = torch.tensor(
            np.array([e.next_state for e in experiences]),
            dtype=torch.float32
        )
        dones = torch.tensor(
            [e.done for e in experiences],
            dtype=torch.float32
        )
        weights = torch.tensor(weights, dtype=torch.float32)

        # Compute Q values
        q_values = self.model(states)
        q_selected = q_values.gather(1, actions.unsqueeze(1)).squeeze()

        # Compute target Q values
        with torch.no_grad():
            next_q = self.target_model(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)

        # Compute TD errors
        td_errors = (target_q - q_selected).detach().cpu().numpy()

        # Weighted MSE loss
        loss = (weights * (q_selected - target_q) ** 2).mean()

        # Update model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update priorities
        self.replay_system.update_priorities(agent_id, indices, np.abs(td_errors))

        # Update target network
        self.step += 1
        if self.step % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        return {
            'loss': loss.item(),
            'mean_td_error': np.abs(td_errors).mean(),
            'mean_q': q_selected.mean().item()
        }
