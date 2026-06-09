"""
GraphRCA-Chorus: Main Model Integration

This module integrates all components into the complete GraphRCA-Chorus system.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any

from .graph_transformer import UnifiedGraphTransformer
from .communication import ChoreographedProtocol, CommunicationManager
from .consensus import SelfOrganizingConsensus, ConsensusModule
from .rag_retriever import RAGRetriever, IncidentRecord
from .contrastive import GraphContrastiveLoss, AnomalyContrastiveLearner
from .gru_refinement import HypothesisRefiner, MultiSourceRefiner
from .lora_adapter import create_lora_config_for_llama


class GraphRCAChorus(nn.Module):
    """
    GraphRCA-Chorus: Choreographed Multi-Agent System for Root Cause Analysis

    Integrates:
    - Graph-Transformer backbone for processing heterogeneous data
    - Choreographed communication protocol for agent interaction
    - Self-organizing consensus mechanism
    - RAG for historical pattern matching
    - Contrastive learning for anomaly detection
    - GRU-based iterative refinement
    """

    def __init__(
        self,
        node_input_dim: int,
        hidden_dim: int = 256,
        num_components: int = 50,
        num_agents: int = 5,
        num_heads: int = 4,
        num_layers: int = 3,
        edge_dim: int = 64,
        num_edge_types: int = 5,
        dropout: float = 0.1,
        config: Optional[Dict] = None
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.num_agents = num_agents

        if config is None:
            config = {}

        # Graph-Transformer backbone
        self.graph_transformer = UnifiedGraphTransformer(
            node_input_dim=node_input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            edge_dim=edge_dim,
            num_edge_types=num_edge_types,
            dropout=dropout
        )

        # Agent state encoder
        self.agent_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Choreographed communication
        self.communication = ChoreographedProtocol(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            bandwidth_budget=config.get('bandwidth_budget', 100.0),
            dropout=dropout
        )

        # Communication manager
        self.comm_manager = CommunicationManager(
            protocol=self.communication,
            max_rounds=config.get('max_comm_rounds', 10),
            convergence_threshold=config.get('comm_convergence', 0.01)
        )

        # Consensus module
        self.consensus = ConsensusModule(
            num_agents=num_agents,
            hidden_dim=hidden_dim,
            num_components=num_components,
            config=config.get('consensus', {})
        )

        # RAG retriever
        self.rag = RAGRetriever(
            node_input_dim=node_input_dim,
            temporal_input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lambda_weight=config.get('lambda_weight', 0.5)
        )

        # Contrastive learning
        self.contrastive = GraphContrastiveLoss(
            input_dim=node_input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            temperature=config.get('temperature', 0.07)
        )

        # Multi-source hypothesis refiner
        self.refiner = MultiSourceRefiner(
            hidden_dim=hidden_dim,
            num_components=num_components,
            num_sources=4,
            num_refinement_steps=config.get('num_refinement_steps', 5)
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_components)
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        metrics_evidence: torch.Tensor,
        log_evidence: torch.Tensor,
        trace_evidence: torch.Tensor,
        affected_mask: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
        edge_time: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the complete system.

        Args:
            node_features: Node features [N, node_input_dim]
            edge_index: Graph connectivity [2, E]
            edge_type: Edge types [E]
            metrics_evidence: Metrics agent evidence [B, hidden_dim]
            log_evidence: Log agent evidence [B, hidden_dim]
            trace_evidence: Trace agent evidence [B, hidden_dim]
            affected_mask: Mask for affected nodes [N]
            edge_weight: Optional edge weights [E, 1]
            edge_time: Optional temporal info [E, 1]
            batch: Batch indices [N]

        Returns:
            Dictionary containing predictions and intermediate outputs
        """
        # Step 1: Graph-Transformer processing
        gt_output = self.graph_transformer(
            x=node_features,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_weight=edge_weight,
            edge_time=edge_time,
            batch=batch
        )

        node_embeddings = gt_output['node_embeddings']
        graph_embedding = gt_output['graph_embedding']

        # Step 2: Create agent states
        # Use graph embedding + specialized evidence for each agent
        batch_size = graph_embedding.size(0)
        agent_states = torch.zeros(
            batch_size, self.num_agents, self.hidden_dim,
            device=node_features.device
        )

        # Assign specialized states to agents
        agent_states[:, 0] = self.agent_encoder(metrics_evidence)
        agent_states[:, 1] = self.agent_encoder(log_evidence)
        agent_states[:, 2] = self.agent_encoder(trace_evidence)
        agent_states[:, 3] = self.agent_encoder(graph_embedding)
        agent_states[:, 4] = self.agent_encoder(
            (metrics_evidence + log_evidence + trace_evidence) / 3
        )

        # Step 3: Consensus
        adjacency_matrix = torch.ones(
            self.num_agents, self.num_agents,
            device=node_features.device
        )
        adjacency_matrix.fill_diagonal_(0)

        # Reshape for consensus
        agent_embs = agent_states.mean(dim=0)  # [num_agents, hidden_dim]
        agent_obs = agent_states.transpose(0, 1)  # [num_agents, B, hidden_dim]

        consensus_logits, consensus_info = self.consensus(
            agent_embeddings=agent_embs,
            agent_observations=agent_obs,
            adjacency_matrix=adjacency_matrix
        )

        # Step 4: Multi-source refinement
        topology_evidence = graph_embedding
        refined_scores, confidence, hypothesis_history = self.refiner(
            metrics_evidence=metrics_evidence,
            log_evidence=log_evidence,
            trace_evidence=trace_evidence,
            topology_evidence=topology_evidence
        )

        # Step 5: Combine predictions
        # Concatenate graph embedding with refined hypothesis
        final_hypothesis = hypothesis_history[-1]
        combined = torch.cat([graph_embedding, final_hypothesis], dim=-1)
        logits = self.classifier(combined)

        # Ensemble with refined scores
        final_logits = 0.6 * logits + 0.4 * refined_scores

        return {
            'logits': final_logits,
            'predictions': F.softmax(final_logits, dim=-1),
            'confidence': confidence,
            'node_embeddings': node_embeddings,
            'graph_embedding': graph_embedding,
            'consensus_info': consensus_info,
            'hypothesis_history': hypothesis_history
        }

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        contrastive_weight: float = 0.1
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.

        Args:
            outputs: Model outputs from forward pass
            labels: Ground truth labels [B]
            node_features: For contrastive loss
            edge_index: For contrastive loss
            contrastive_weight: Weight for contrastive loss

        Returns:
            Dictionary of loss components
        """
        # Classification loss
        cls_loss = F.cross_entropy(outputs['logits'], labels)

        # Confidence calibration loss
        predictions = outputs['predictions'].argmax(dim=-1)
        correct = (predictions == labels).float()
        conf_loss = F.binary_cross_entropy(
            outputs['confidence'].squeeze(), correct
        )

        # Contrastive loss
        contrast_loss, _, _ = self.contrastive(
            node_features=node_features,
            edge_index=edge_index
        )

        # Total loss
        total_loss = cls_loss + 0.1 * conf_loss + contrastive_weight * contrast_loss

        return {
            'total_loss': total_loss,
            'classification_loss': cls_loss,
            'confidence_loss': conf_loss,
            'contrastive_loss': contrast_loss
        }


class GraphRCAInference:
    """
    Inference wrapper for GraphRCA-Chorus with RAG integration.
    """

    def __init__(
        self,
        model: GraphRCAChorus,
        rag_retriever: RAGRetriever,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.model.eval()
        self.rag = rag_retriever
        self.device = device

    @torch.no_grad()
    def predict(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        metrics_evidence: torch.Tensor,
        log_evidence: torch.Tensor,
        trace_evidence: torch.Tensor,
        affected_mask: torch.Tensor,
        time_series: Optional[torch.Tensor] = None,
        top_k: int = 5,
        use_rag: bool = True
    ) -> Dict[str, Any]:
        """
        Make prediction with optional RAG context.

        Returns:
            Dictionary with predictions and explanations
        """
        # Move to device
        node_features = node_features.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_type = edge_type.to(self.device)
        metrics_evidence = metrics_evidence.to(self.device)
        log_evidence = log_evidence.to(self.device)
        trace_evidence = trace_evidence.to(self.device)
        affected_mask = affected_mask.to(self.device)

        # Retrieve similar incidents if RAG enabled
        rag_context = None
        if use_rag and time_series is not None:
            time_series = time_series.to(self.device)
            similar_incidents = self.rag.retrieve_similar(
                node_features=node_features,
                edge_index=edge_index,
                affected_mask=affected_mask,
                time_series=time_series,
                top_k=5
            )
            rag_context = self.rag.format_retrieval_context(similar_incidents)

        # Forward pass
        outputs = self.model(
            node_features=node_features,
            edge_index=edge_index,
            edge_type=edge_type,
            metrics_evidence=metrics_evidence,
            log_evidence=log_evidence,
            trace_evidence=trace_evidence,
            affected_mask=affected_mask
        )

        # Get top-k predictions
        probs = outputs['predictions'][0]
        confidence = outputs['confidence'][0].item()

        top_k_probs, top_k_indices = probs.topk(top_k)

        results = {
            'top_k_indices': top_k_indices.cpu().numpy(),
            'top_k_probabilities': top_k_probs.cpu().numpy(),
            'confidence': confidence,
            'rag_context': rag_context,
            'consensus_converged': outputs['consensus_info'].get('converged', False),
            'num_iterations': outputs['consensus_info'].get('iterations', 0)
        }

        return results
