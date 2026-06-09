"""
Low-Rank Adaptation (LoRA) Strategy for GraphRCA-Chorus

This module implements the modified LoRA architecture with task-specific
and shared components to prevent catastrophic forgetting.

Key components:
- Shared + Task-specific LoRA decomposition
- Adaptive rank allocation
- Domain expertise preservation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from peft import LoraConfig, get_peft_model
import math


class SharedTaskLoRALayer(nn.Module):
    """
    Modified LoRA layer with shared and task-specific components.

    Implements:
    ΔW = B_shared @ A_shared + B_task @ A_task

    where shared matrices preserve general reasoning while task-specific
    matrices capture domain expertise.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r_shared: int = 16,
        r_task: int = 16,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.1
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r_shared = r_shared
        self.r_task = r_task
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / (r_shared + r_task)

        # Shared components (preserve general reasoning)
        self.A_shared = nn.Parameter(
            torch.zeros(in_features, r_shared)
        )
        self.B_shared = nn.Parameter(
            torch.zeros(r_shared, out_features)
        )

        # Task-specific components (capture domain expertise)
        self.A_task = nn.Parameter(
            torch.zeros(in_features, r_task)
        )
        self.B_task = nn.Parameter(
            torch.zeros(r_task, out_features)
        )

        self.lora_dropout = nn.Dropout(lora_dropout)

        # Initialize
        self._init_weights()

    def _init_weights(self):
        """Initialize LoRA weights."""
        # Initialize A matrices with Kaiming uniform
        nn.init.kaiming_uniform_(self.A_shared, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A_task, a=math.sqrt(5))

        # Initialize B matrices to zero (start with identity)
        nn.init.zeros_(self.B_shared)
        nn.init.zeros_(self.B_task)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute LoRA output.

        Args:
            x: Input tensor [*, in_features]

        Returns:
            LoRA delta [*, out_features]
        """
        x = self.lora_dropout(x)

        # Shared pathway
        shared_out = x @ self.A_shared @ self.B_shared

        # Task-specific pathway
        task_out = x @ self.A_task @ self.B_task

        # Combined with scaling
        return (shared_out + task_out) * self.scaling


class AdaptiveRankScheduler:
    """
    Implements adaptive rank allocation during training.

    r_shared = floor(r_total / (1 + e^{-τ(n - n_0)}))

    This allows gradual specialization while maintaining base capabilities.
    """

    def __init__(
        self,
        r_total: int = 32,
        tau: float = 0.001,
        n0: int = 10000,
        min_shared_ratio: float = 0.3
    ):
        self.r_total = r_total
        self.tau = tau
        self.n0 = n0
        self.min_shared_ratio = min_shared_ratio

    def get_rank_allocation(
        self,
        current_step: int
    ) -> Tuple[int, int]:
        """
        Get current rank allocation for shared and task-specific components.

        Args:
            current_step: Current training iteration

        Returns:
            Tuple of (r_shared, r_task)
        """
        # Sigmoid-based allocation
        sigmoid = 1.0 / (1.0 + math.exp(-self.tau * (current_step - self.n0)))
        r_shared = int(self.r_total * sigmoid)

        # Ensure minimum shared ratio
        min_shared = int(self.r_total * self.min_shared_ratio)
        r_shared = max(r_shared, min_shared)
        r_shared = min(r_shared, self.r_total - 1)

        r_task = self.r_total - r_shared

        return r_shared, r_task


class LoRAManager(nn.Module):
    """
    Manages LoRA layers for all target modules in a model.

    Handles:
    - Layer creation and registration
    - Rank scheduling during training
    - Weight merging and unmerging
    """

    def __init__(
        self,
        target_modules: List[str],
        r_total: int = 32,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.1,
        use_adaptive_rank: bool = True
    ):
        super().__init__()

        self.target_modules = target_modules
        self.r_total = r_total
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.use_adaptive_rank = use_adaptive_rank

        self.lora_layers: Dict[str, SharedTaskLoRALayer] = {}
        self.rank_scheduler = AdaptiveRankScheduler(r_total)
        self.current_step = 0

    def create_lora_layer(
        self,
        name: str,
        in_features: int,
        out_features: int
    ) -> SharedTaskLoRALayer:
        """Create and register a new LoRA layer."""
        r_shared, r_task = self.rank_scheduler.get_rank_allocation(
            self.current_step
        )

        layer = SharedTaskLoRALayer(
            in_features=in_features,
            out_features=out_features,
            r_shared=r_shared,
            r_task=r_task,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout
        )

        self.lora_layers[name] = layer
        return layer

    def step(self) -> None:
        """Increment training step for adaptive rank scheduling."""
        self.current_step += 1

    def update_ranks(self) -> None:
        """Update ranks for all layers based on current step."""
        if not self.use_adaptive_rank:
            return

        r_shared, r_task = self.rank_scheduler.get_rank_allocation(
            self.current_step
        )

        # Note: In practice, rank changes require careful handling
        # This is a simplified version that logs the target ranks
        pass

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get all trainable LoRA parameters."""
        params = []
        for layer in self.lora_layers.values():
            params.extend([
                layer.A_shared, layer.B_shared,
                layer.A_task, layer.B_task
            ])
        return params


class LoRAWrapper(nn.Module):
    """
    Wraps a linear layer with LoRA adaptation.
    """

    def __init__(
        self,
        original_layer: nn.Linear,
        r_shared: int = 16,
        r_task: int = 16,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.1,
        merge_weights: bool = False
    ):
        super().__init__()

        self.original = original_layer
        self.merge_weights = merge_weights

        self.lora = SharedTaskLoRALayer(
            in_features=original_layer.in_features,
            out_features=original_layer.out_features,
            r_shared=r_shared,
            r_task=r_task,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with LoRA."""
        original_out = self.original(x)
        lora_out = self.lora(x)
        return original_out + lora_out

    def merge(self) -> None:
        """Merge LoRA weights into original layer."""
        if self.merge_weights:
            return

        # Compute LoRA delta weight
        delta_W = (
            self.lora.A_shared @ self.lora.B_shared +
            self.lora.A_task @ self.lora.B_task
        ) * self.lora.scaling

        # Add to original weight
        self.original.weight.data += delta_W.T
        self.merge_weights = True

    def unmerge(self) -> None:
        """Unmerge LoRA weights from original layer."""
        if not self.merge_weights:
            return

        delta_W = (
            self.lora.A_shared @ self.lora.B_shared +
            self.lora.A_task @ self.lora.B_task
        ) * self.lora.scaling

        self.original.weight.data -= delta_W.T
        self.merge_weights = False


def apply_lora_to_model(
    model: nn.Module,
    target_modules: List[str],
    r_shared: int = 16,
    r_task: int = 16,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.1
) -> nn.Module:
    """
    Apply LoRA to specified modules in a model.

    Args:
        model: Base model to adapt
        target_modules: List of module names to apply LoRA
        r_shared: Rank for shared components
        r_task: Rank for task-specific components
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout rate for LoRA

    Returns:
        Model with LoRA applied
    """
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # Replace with LoRA wrapper
                parent_name = '.'.join(name.split('.')[:-1])
                child_name = name.split('.')[-1]

                parent = model
                for part in parent_name.split('.'):
                    if part:
                        parent = getattr(parent, part)

                wrapped = LoRAWrapper(
                    original_layer=module,
                    r_shared=r_shared,
                    r_task=r_task,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout
                )

                setattr(parent, child_name, wrapped)

    # Freeze original parameters
    for name, param in model.named_parameters():
        if 'lora' not in name.lower():
            param.requires_grad = False

    return model


class LoRATrainer:
    """
    Trainer for LoRA-adapted models with forgetting prevention.

    Implements:
    - Gradient-based training on LoRA parameters only
    - Rank scheduling
    - Regularization to prevent forgetting
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        rank_scheduler: Optional[AdaptiveRankScheduler] = None,
        forgetting_weight: float = 0.01
    ):
        self.model = model
        self.optimizer = optimizer
        self.rank_scheduler = rank_scheduler
        self.forgetting_weight = forgetting_weight
        self.step_count = 0

        # Store initial shared weights for forgetting prevention
        self.initial_shared_weights = {}
        self._store_initial_weights()

    def _store_initial_weights(self) -> None:
        """Store initial shared weights for regularization."""
        for name, module in self.model.named_modules():
            if isinstance(module, LoRAWrapper):
                self.initial_shared_weights[name] = {
                    'A_shared': module.lora.A_shared.data.clone(),
                    'B_shared': module.lora.B_shared.data.clone()
                }

    def compute_forgetting_loss(self) -> torch.Tensor:
        """
        Compute regularization loss to prevent forgetting in shared components.
        """
        loss = torch.tensor(0.0, device=next(self.model.parameters()).device)

        for name, module in self.model.named_modules():
            if isinstance(module, LoRAWrapper) and name in self.initial_shared_weights:
                initial = self.initial_shared_weights[name]

                # L2 distance from initial shared weights
                loss += (module.lora.A_shared - initial['A_shared']).pow(2).sum()
                loss += (module.lora.B_shared - initial['B_shared']).pow(2).sum()

        return loss * self.forgetting_weight

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Perform one training step.

        Args:
            batch: Input batch with 'input_ids', 'labels', etc.
            criterion: Loss function

        Returns:
            Dictionary of loss values
        """
        self.optimizer.zero_grad()

        # Forward pass
        outputs = self.model(**batch)
        task_loss = criterion(outputs.logits, batch['labels'])

        # Forgetting prevention loss
        forgetting_loss = self.compute_forgetting_loss()

        # Total loss
        total_loss = task_loss + forgetting_loss

        # Backward pass
        total_loss.backward()
        self.optimizer.step()

        self.step_count += 1

        return {
            'total_loss': total_loss.item(),
            'task_loss': task_loss.item(),
            'forgetting_loss': forgetting_loss.item()
        }

    def get_trainable_param_count(self) -> int:
        """Get number of trainable parameters."""
        return sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )


def create_lora_config_for_llama(
    r_total: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.1
) -> LoraConfig:
    """
    Create LoRA config for Llama-3 model.

    Args:
        r_total: Total rank for LoRA
        lora_alpha: LoRA alpha scaling
        lora_dropout: Dropout rate

    Returns:
        LoraConfig for PEFT
    """
    return LoraConfig(
        r=r_total,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )
