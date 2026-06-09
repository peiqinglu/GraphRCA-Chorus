"""
GraphRCA-Chorus: Main Entry Point

This script provides the main entry point for training and inference
of the GraphRCA-Chorus system.
"""

import argparse
import torch
import yaml
from pathlib import Path
import logging

from src.models import GraphRCAChorus, GraphRCAInference
from src.training import GraphRCATrainer
from src.data import create_dataloaders, generate_sample_data

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train(args):
    """Train GraphRCA-Chorus model."""
    logger.info("Starting training...")

    # Load configuration
    config = load_config(args.config)

    # Set device
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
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

    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        args.train_data,
        args.val_data,
        batch_size=config.get('training', {}).get('batch_size', 16),
        hidden_dim=model_config.get('hidden_dim', 256)
    )

    # Create trainer
    trainer = GraphRCATrainer(model, config, device)

    # Load checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    results = trainer.train(train_loader, val_loader, args.output_dir)

    logger.info(f"Training complete! Best accuracy: {results['best_acc']:.4f}")

    return results


def evaluate(args):
    """Evaluate trained model."""
    logger.info("Starting evaluation...")

    # Load configuration
    config = load_config(args.config)

    # Set device
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'

    # Create model
    model_config = config.get('model', {})
    model = GraphRCAChorus(
        node_input_dim=model_config.get('node_input_dim', 128),
        hidden_dim=model_config.get('hidden_dim', 256),
        num_components=model_config.get('num_components', 50),
        num_agents=config.get('agent', {}).get('num_agents', 5),
        config=config
    )

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Create data loader
    _, val_loader = create_dataloaders(
        args.test_data,
        args.test_data,
        batch_size=config.get('training', {}).get('batch_size', 16)
    )

    # Evaluate
    trainer = GraphRCATrainer(model, config, device)
    metrics = trainer.evaluate(val_loader)

    logger.info(f"Evaluation results: {metrics}")

    return metrics


def inference(args):
    """Run inference on a single sample."""
    logger.info("Running inference...")

    # Load configuration
    config = load_config(args.config)

    # Set device
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'

    # Create and load model
    model_config = config.get('model', {})
    model = GraphRCAChorus(
        node_input_dim=model_config.get('node_input_dim', 128),
        hidden_dim=model_config.get('hidden_dim', 256),
        num_components=model_config.get('num_components', 50),
        num_agents=config.get('agent', {}).get('num_agents', 5),
        config=config
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Create inference wrapper
    inference_wrapper = GraphRCAInference(model, None, device)

    # Load input data
    import json
    with open(args.input, 'r') as f:
        data = json.load(f)

    # Prepare input tensors
    num_nodes = len(data['nodes'])
    hidden_dim = model_config.get('hidden_dim', 256)

    node_features = torch.zeros(num_nodes, hidden_dim)
    for i, node in enumerate(data['nodes']):
        if 'features' in node:
            feat = torch.tensor(node['features'][:hidden_dim])
            node_features[i, :len(feat)] = feat

    edge_list = [[e['source'], e['target']] for e in data['edges']]
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    edge_type = torch.tensor([e.get('type', 0) for e in data['edges']], dtype=torch.long)

    affected_mask = torch.zeros(num_nodes, dtype=torch.bool)
    for idx in data.get('affected_nodes', []):
        affected_mask[idx] = True

    metrics_evidence = torch.tensor(
        data.get('metrics_evidence', [0.0] * hidden_dim)[:hidden_dim]
    ).unsqueeze(0)
    log_evidence = torch.tensor(
        data.get('log_evidence', [0.0] * hidden_dim)[:hidden_dim]
    ).unsqueeze(0)
    trace_evidence = torch.tensor(
        data.get('trace_evidence', [0.0] * hidden_dim)[:hidden_dim]
    ).unsqueeze(0)

    # Run prediction
    result = inference_wrapper.predict(
        node_features=node_features,
        edge_index=edge_index,
        edge_type=edge_type,
        metrics_evidence=metrics_evidence,
        log_evidence=log_evidence,
        trace_evidence=trace_evidence,
        affected_mask=affected_mask,
        top_k=args.top_k
    )

    # Print results
    logger.info("\n=== Root Cause Analysis Results ===")
    logger.info(f"Top-{args.top_k} predictions:")
    for i, (idx, prob) in enumerate(zip(result['top_k_indices'], result['top_k_probabilities'])):
        node_name = data['nodes'][idx]['name'] if idx < len(data['nodes']) else f"Node {idx}"
        logger.info(f"  {i+1}. {node_name}: {prob:.4f}")
    logger.info(f"Confidence: {result['confidence']:.4f}")
    logger.info(f"Consensus converged: {result['consensus_converged']}")

    return result


def generate_data(args):
    """Generate sample training data."""
    logger.info("Generating sample data...")

    generate_sample_data(
        num_samples=args.num_samples,
        num_services=args.num_services,
        hidden_dim=args.hidden_dim,
        output_path=args.output
    )

    logger.info(f"Generated {args.num_samples} samples")


def main():
    parser = argparse.ArgumentParser(description='GraphRCA-Chorus: Root Cause Analysis')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--config', type=str, default='config/config.yaml')
    train_parser.add_argument('--train_data', type=str, required=True)
    train_parser.add_argument('--val_data', type=str, required=True)
    train_parser.add_argument('--output_dir', type=str, default='./outputs')
    train_parser.add_argument('--resume', type=str, default=None)
    train_parser.add_argument('--cpu', action='store_true')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the model')
    eval_parser.add_argument('--config', type=str, default='config/config.yaml')
    eval_parser.add_argument('--checkpoint', type=str, required=True)
    eval_parser.add_argument('--test_data', type=str, required=True)
    eval_parser.add_argument('--cpu', action='store_true')

    # Inference command
    infer_parser = subparsers.add_parser('inference', help='Run inference')
    infer_parser.add_argument('--config', type=str, default='config/config.yaml')
    infer_parser.add_argument('--checkpoint', type=str, required=True)
    infer_parser.add_argument('--input', type=str, required=True)
    infer_parser.add_argument('--top_k', type=int, default=5)
    infer_parser.add_argument('--cpu', action='store_true')

    # Generate data command
    gen_parser = subparsers.add_parser('generate', help='Generate sample data')
    gen_parser.add_argument('--num_samples', type=int, default=100)
    gen_parser.add_argument('--num_services', type=int, default=20)
    gen_parser.add_argument('--hidden_dim', type=int, default=128)
    gen_parser.add_argument('--output', type=str, default='./data/sample/generated.json')

    args = parser.parse_args()

    if args.command == 'train':
        train(args)
    elif args.command == 'evaluate':
        evaluate(args)
    elif args.command == 'inference':
        inference(args)
    elif args.command == 'generate':
        generate_data(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
