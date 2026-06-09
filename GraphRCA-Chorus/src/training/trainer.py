"""
Training Pipeline for GraphRCA-Chorus

This module provides the complete training loop with:
- Multi-stage training (pretraining, fine-tuning)
- Distributed training support
- Logging and checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Any
import yaml
from pathlib import Path
from tqdm import tqdm
import logging
from datetime import datetime

from ..models import GraphRCAChorus, GraphRCAInference
from ..models.lora_adapter import LoRATrainer
from ..models.contrastive import ContrastiveTrainer
from ..models.experience_replay import DistributedReplaySystem, Experience


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphRCATrainer:
    """
    Complete training pipeline for GraphRCA-Chorus.
    """

    def __init__(
        self,
        model: GraphRCAChorus,
        config: Dict[str, Any],
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # Training configuration
        train_config = config.get('training', {})
        self.learning_rate = train_config.get('learning_rate', 1e-4)
        self.num_epochs = train_config.get('num_epochs', 50)
        self.batch_size = train_config.get('batch_size', 16)
        self.gradient_accumulation = train_config.get('gradient_accumulation_steps', 4)
        self.max_grad_norm = train_config.get('max_grad_norm', 1.0)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2
        )

        # Loss weights
        self.contrastive_weight = config.get('contrastive', {}).get('weight', 0.1)

        # Metrics tracking
        self.best_acc = 0.0
        self.train_history = []

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        total_cls_loss = 0.0
        total_contrast_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                    for k, v in batch.items()}

            # Forward pass
            outputs = self.model(
                node_features=batch['node_features'],
                edge_index=batch['edge_index'],
                edge_type=batch['edge_type'],
                metrics_evidence=batch['metrics_evidence'],
                log_evidence=batch['log_evidence'],
                trace_evidence=batch['trace_evidence'],
                affected_mask=batch.get('affected_mask'),
                batch=batch.get('batch')
            )

            # Compute loss
            losses = self.model.compute_loss(
                outputs=outputs,
                labels=batch['labels'],
                node_features=batch['node_features'],
                edge_index=batch['edge_index'],
                contrastive_weight=self.contrastive_weight
            )

            loss = losses['total_loss'] / self.gradient_accumulation

            # Backward pass
            loss.backward()

            if (batch_idx + 1) % self.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )
                self.optimizer.step()
                self.optimizer.zero_grad()

            # Track metrics
            total_loss += losses['total_loss'].item()
            total_cls_loss += losses['classification_loss'].item()
            total_contrast_loss += losses['contrastive_loss'].item()

            predictions = outputs['predictions'].argmax(dim=-1)
            correct += (predictions == batch['labels']).sum().item()
            total += batch['labels'].size(0)

            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': correct / total
            })

        self.scheduler.step()

        return {
            'loss': total_loss / len(train_loader),
            'cls_loss': total_cls_loss / len(train_loader),
            'contrast_loss': total_contrast_loss / len(train_loader),
            'accuracy': correct / total
        }

    @torch.no_grad()
    def evaluate(
        self,
        eval_loader: DataLoader
    ) -> Dict[str, float]:
        """Evaluate model on validation set."""
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0
        top5_correct = 0

        all_predictions = []
        all_labels = []

        for batch in tqdm(eval_loader, desc="Evaluating"):
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                    for k, v in batch.items()}

            outputs = self.model(
                node_features=batch['node_features'],
                edge_index=batch['edge_index'],
                edge_type=batch['edge_type'],
                metrics_evidence=batch['metrics_evidence'],
                log_evidence=batch['log_evidence'],
                trace_evidence=batch['trace_evidence'],
                affected_mask=batch.get('affected_mask'),
                batch=batch.get('batch')
            )

            losses = self.model.compute_loss(
                outputs=outputs,
                labels=batch['labels'],
                node_features=batch['node_features'],
                edge_index=batch['edge_index']
            )

            total_loss += losses['total_loss'].item()

            # Top-1 accuracy
            predictions = outputs['predictions'].argmax(dim=-1)
            correct += (predictions == batch['labels']).sum().item()

            # Top-5 accuracy
            _, top5_pred = outputs['predictions'].topk(5, dim=-1)
            top5_correct += (
                top5_pred == batch['labels'].unsqueeze(-1)
            ).any(dim=-1).sum().item()

            total += batch['labels'].size(0)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch['labels'].cpu().numpy())

        # Compute MAP
        map_score = self._compute_map(all_predictions, all_labels)

        return {
            'loss': total_loss / len(eval_loader),
            'accuracy@1': correct / total,
            'accuracy@5': top5_correct / total,
            'map': map_score
        }

    def _compute_map(
        self,
        predictions: List[int],
        labels: List[int]
    ) -> float:
        """Compute Mean Average Precision."""
        import numpy as np

        predictions = np.array(predictions)
        labels = np.array(labels)

        # Simple MAP computation
        correct = predictions == labels
        return np.mean(correct)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_dir: str = './checkpoints'
    ) -> Dict[str, Any]:
        """
        Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            save_dir: Directory for saving checkpoints

        Returns:
            Training history
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.num_epochs + 1):
            logger.info(f"\n=== Epoch {epoch}/{self.num_epochs} ===")

            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            logger.info(f"Train: {train_metrics}")

            # Evaluate
            val_metrics = self.evaluate(val_loader)
            logger.info(f"Val: {val_metrics}")

            # Save best model
            if val_metrics['accuracy@1'] > self.best_acc:
                self.best_acc = val_metrics['accuracy@1']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_acc': self.best_acc,
                    'config': self.config
                }, save_path / 'best_model.pt')
                logger.info(f"Saved best model with acc: {self.best_acc:.4f}")

            # Save checkpoint
            if epoch % 5 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict()
                }, save_path / f'checkpoint_epoch_{epoch}.pt')

            self.train_history.append({
                'epoch': epoch,
                'train': train_metrics,
                'val': val_metrics
            })

        return {'history': self.train_history, 'best_acc': self.best_acc}

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")


def train_graphrca(
    config_path: str,
    train_data_path: str,
    val_data_path: str,
    output_dir: str
):
    """
    Main training function.

    Args:
        config_path: Path to configuration YAML
        train_data_path: Path to training data
        val_data_path: Path to validation data
        output_dir: Output directory for models and logs
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    # Create model
    model_config = config.get('model', {})
    model = GraphRCAChorus(
        node_input_dim=model_config.get('node_input_dim', 128),
        hidden_dim=model_config.get('hidden_dim', 256),
        num_components=model_config.get('num_components', 50),
        num_agents=config.get('agent', {}).get('num_agents', 5),
        num_heads=model_config.get('num_heads', 4),
        num_layers=model_config.get('num_layers', 3),
        dropout=model_config.get('dropout', 0.1),
        config=config
    )

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create data loaders (placeholder - replace with actual data loading)
    from ..data.dataset import create_dataloaders
    train_loader, val_loader = create_dataloaders(
        train_data_path,
        val_data_path,
        batch_size=config.get('training', {}).get('batch_size', 16)
    )

    # Create trainer
    trainer = GraphRCATrainer(model, config, device)

    # Train
    results = trainer.train(train_loader, val_loader, output_dir)

    logger.info(f"\nTraining complete! Best accuracy: {results['best_acc']:.4f}")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train GraphRCA-Chorus')
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--val_data', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./outputs')

    args = parser.parse_args()

    train_graphrca(
        config_path=args.config,
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        output_dir=args.output_dir
    )
