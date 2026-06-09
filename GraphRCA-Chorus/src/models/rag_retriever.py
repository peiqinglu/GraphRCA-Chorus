"""
Retrieval-Augmented Fault Pattern Mining for GraphRCA-Chorus

This module implements RAG capabilities for leveraging historical fault patterns.
Uses dual-embedding approach combining structural and temporal embeddings.

Key components:
- Dual embedding (structural + temporal)
- Learned distance metric for retrieval
- Vector database integration with FAISS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import faiss
import json
from pathlib import Path
from dataclasses import dataclass


@dataclass
class IncidentRecord:
    """Record structure for historical incidents."""
    incident_id: str
    timestamp: float
    affected_services: List[str]
    root_cause: str
    symptoms: List[str]
    resolution: str
    structural_embedding: Optional[np.ndarray] = None
    temporal_embedding: Optional[np.ndarray] = None
    combined_embedding: Optional[np.ndarray] = None


class StructuralEncoder(nn.Module):
    """
    Encodes structural patterns of affected component subgraphs.

    e_struct = GraphPool({h_v^{(L)} : v ∈ V_affected})

    Uses graph neural network to capture structural relationships.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # GNN layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.LayerNorm(hidden_dim)
                )
            )

        # Attention pooling
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        affected_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode affected subgraph.

        Args:
            node_features: Node feature matrix [N, input_dim]
            edge_index: Graph connectivity [2, E]
            affected_mask: Boolean mask for affected nodes [N]

        Returns:
            Structural embedding [hidden_dim]
        """
        h = self.input_proj(node_features)

        # Simple message passing (mean aggregation)
        for layer in self.layers:
            # Aggregate neighbor features
            row, col = edge_index
            h_neighbors = torch.zeros_like(h)
            h_neighbors.index_add_(0, row, h[col])

            # Count neighbors for normalization
            degree = torch.zeros(h.size(0), device=h.device)
            degree.index_add_(0, row, torch.ones(col.size(0), device=h.device))
            degree = degree.clamp(min=1).unsqueeze(-1)

            h_agg = h_neighbors / degree
            h = layer(h + h_agg)

        # Select affected nodes
        h_affected = h[affected_mask]

        # Attention pooling
        attn_weights = self.attn_pool(h_affected)
        attn_weights = F.softmax(attn_weights, dim=0)
        embedding = (h_affected * attn_weights).sum(dim=0)

        return embedding


class TemporalPatternEncoder(nn.Module):
    """
    Encodes temporal dynamics of incidents.

    e_temp = TemporalTransformer({(x_t, t) : t ∈ [t_start, t_end]})
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        max_seq_len: int = 1000,
        dropout: float = 0.1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Learnable positional encoding
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # Temporal pooling
        self.pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        time_series: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode temporal patterns.

        Args:
            time_series: Time series features [B, T, input_dim]
            timestamps: Optional time indices [B, T]
            mask: Optional padding mask [B, T]

        Returns:
            Temporal embedding [B, hidden_dim]
        """
        B, T, _ = time_series.shape

        h = self.input_proj(time_series)

        # Add positional encoding
        if timestamps is not None:
            pos = self.pos_embedding(timestamps.long())
        else:
            positions = torch.arange(T, device=h.device).unsqueeze(0).expand(B, -1)
            pos = self.pos_embedding(positions)

        h = h + pos

        # Apply transformer
        if mask is not None:
            h = self.transformer(h, src_key_padding_mask=mask)
        else:
            h = self.transformer(h)

        # Attention pooling over time
        attn_weights = self.pool(h)
        attn_weights = F.softmax(attn_weights, dim=1)
        embedding = (h * attn_weights).sum(dim=1)

        return embedding


class LearnedDistanceMetric(nn.Module):
    """
    Learned distance metric for improved retrieval precision.

    d(e_1, e_2) = ||f_θ(e_1) - f_θ(e_2)||_2

    where f_θ is a learned transformation emphasizing discriminative features.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        output_dim: Optional[int] = None
    ):
        super().__init__()

        if output_dim is None:
            output_dim = embedding_dim

        self.transform = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """Transform embedding for distance computation."""
        return self.transform(embedding)

    def compute_distance(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor
    ) -> torch.Tensor:
        """Compute learned distance between embeddings."""
        transformed1 = self.forward(emb1)
        transformed2 = self.forward(emb2)
        return torch.norm(transformed1 - transformed2, p=2, dim=-1)


class DualEmbeddingEncoder(nn.Module):
    """
    Creates dual embeddings combining structural and temporal information.

    e_incident = λ · e_struct + (1-λ) · e_temp
    """

    def __init__(
        self,
        node_input_dim: int,
        temporal_input_dim: int,
        hidden_dim: int,
        lambda_weight: float = 0.5
    ):
        super().__init__()

        self.lambda_weight = lambda_weight

        self.structural_encoder = StructuralEncoder(
            input_dim=node_input_dim,
            hidden_dim=hidden_dim
        )

        self.temporal_encoder = TemporalPatternEncoder(
            input_dim=temporal_input_dim,
            hidden_dim=hidden_dim
        )

        self.distance_metric = LearnedDistanceMetric(
            embedding_dim=hidden_dim
        )

    def encode_incident(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        affected_mask: torch.Tensor,
        time_series: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Create dual embedding for an incident.

        Returns:
            Tuple of (combined_embedding, structural_embedding, temporal_embedding)
        """
        # Structural embedding
        e_struct = self.structural_encoder(
            node_features, edge_index, affected_mask
        )

        # Temporal embedding
        e_temp = self.temporal_encoder(time_series.unsqueeze(0)).squeeze(0)

        # Combined embedding
        e_combined = (
            self.lambda_weight * e_struct +
            (1 - self.lambda_weight) * e_temp
        )

        return e_combined, e_struct, e_temp


class VectorDatabase:
    """
    Vector database for storing and retrieving historical incident embeddings.
    Uses FAISS for efficient approximate nearest neighbor search.
    """

    def __init__(
        self,
        embedding_dim: int,
        index_type: str = "IVF100,Flat",
        use_gpu: bool = False
    ):
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu

        # Create FAISS index
        if index_type == "Flat":
            self.index = faiss.IndexFlatL2(embedding_dim)
        else:
            # IVF index for larger databases
            quantizer = faiss.IndexFlatL2(embedding_dim)
            self.index = faiss.IndexIVFFlat(
                quantizer, embedding_dim, 100
            )

        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        # Incident storage
        self.incidents: Dict[int, IncidentRecord] = {}
        self.next_id = 0
        self.is_trained = False

    def add_incident(
        self,
        incident: IncidentRecord,
        embedding: np.ndarray
    ) -> int:
        """
        Add incident to the database.

        Args:
            incident: Incident record
            embedding: Combined embedding for the incident

        Returns:
            Internal ID assigned to the incident
        """
        # Ensure embedding is the right shape
        embedding = embedding.reshape(1, -1).astype(np.float32)

        # Train index if needed (for IVF indices)
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            if self.next_id >= 100:  # Minimum training data
                # Collect all existing embeddings for training
                all_embs = np.vstack([
                    inc.combined_embedding.reshape(1, -1)
                    for inc in self.incidents.values()
                    if inc.combined_embedding is not None
                ])
                all_embs = np.vstack([all_embs, embedding]).astype(np.float32)
                self.index.train(all_embs)
                self.is_trained = True

        # Add to index
        self.index.add(embedding)

        # Store incident
        internal_id = self.next_id
        incident.combined_embedding = embedding.flatten()
        self.incidents[internal_id] = incident
        self.next_id += 1

        return internal_id

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10
    ) -> List[Tuple[IncidentRecord, float]]:
        """
        Search for similar incidents.

        Args:
            query_embedding: Query embedding
            top_k: Number of results to return

        Returns:
            List of (incident, distance) tuples
        """
        query = query_embedding.reshape(1, -1).astype(np.float32)

        # Handle case where index isn't trained yet
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            if self.next_id < 100:
                # Fall back to brute force for small databases
                flat_index = faiss.IndexFlatL2(self.embedding_dim)
                for inc in self.incidents.values():
                    if inc.combined_embedding is not None:
                        flat_index.add(
                            inc.combined_embedding.reshape(1, -1).astype(np.float32)
                        )
                distances, indices = flat_index.search(query, min(top_k, self.next_id))
            else:
                return []
        else:
            distances, indices = self.index.search(query, min(top_k, self.next_id))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx in self.incidents:
                results.append((self.incidents[idx], float(dist)))

        return results

    def save(self, path: str) -> None:
        """Save database to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(
            faiss.index_gpu_to_cpu(self.index) if self.use_gpu else self.index,
            str(path / "index.faiss")
        )

        # Save incidents
        incidents_data = {}
        for idx, inc in self.incidents.items():
            incidents_data[idx] = {
                'incident_id': inc.incident_id,
                'timestamp': inc.timestamp,
                'affected_services': inc.affected_services,
                'root_cause': inc.root_cause,
                'symptoms': inc.symptoms,
                'resolution': inc.resolution,
                'combined_embedding': inc.combined_embedding.tolist()
                if inc.combined_embedding is not None else None
            }

        with open(path / "incidents.json", 'w') as f:
            json.dump({
                'next_id': self.next_id,
                'incidents': incidents_data
            }, f)

    def load(self, path: str) -> None:
        """Load database from disk."""
        path = Path(path)

        # Load FAISS index
        self.index = faiss.read_index(str(path / "index.faiss"))
        if self.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        # Load incidents
        with open(path / "incidents.json", 'r') as f:
            data = json.load(f)

        self.next_id = data['next_id']
        self.incidents = {}

        for idx, inc_data in data['incidents'].items():
            self.incidents[int(idx)] = IncidentRecord(
                incident_id=inc_data['incident_id'],
                timestamp=inc_data['timestamp'],
                affected_services=inc_data['affected_services'],
                root_cause=inc_data['root_cause'],
                symptoms=inc_data['symptoms'],
                resolution=inc_data['resolution'],
                combined_embedding=np.array(inc_data['combined_embedding'])
                if inc_data['combined_embedding'] else None
            )


class RAGRetriever(nn.Module):
    """
    Retrieval-Augmented Generation component for fault pattern mining.

    Combines:
    - Dual embedding encoder
    - Vector database for historical incidents
    - Learned distance metric for improved retrieval
    """

    def __init__(
        self,
        node_input_dim: int,
        temporal_input_dim: int,
        hidden_dim: int,
        lambda_weight: float = 0.5,
        use_gpu: bool = False
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Embedding encoder
        self.encoder = DualEmbeddingEncoder(
            node_input_dim=node_input_dim,
            temporal_input_dim=temporal_input_dim,
            hidden_dim=hidden_dim,
            lambda_weight=lambda_weight
        )

        # Vector database
        self.vector_db = VectorDatabase(
            embedding_dim=hidden_dim,
            use_gpu=use_gpu
        )

    def encode_and_store(
        self,
        incident: IncidentRecord,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        affected_mask: torch.Tensor,
        time_series: torch.Tensor
    ) -> int:
        """
        Encode incident and store in database.

        Returns:
            Database ID for the incident
        """
        with torch.no_grad():
            combined, struct, temp = self.encoder.encode_incident(
                node_features, edge_index, affected_mask, time_series
            )

            incident.structural_embedding = struct.cpu().numpy()
            incident.temporal_embedding = temp.cpu().numpy()

            db_id = self.vector_db.add_incident(
                incident, combined.cpu().numpy()
            )

        return db_id

    def retrieve_similar(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        affected_mask: torch.Tensor,
        time_series: torch.Tensor,
        top_k: int = 10
    ) -> List[Tuple[IncidentRecord, float]]:
        """
        Retrieve similar historical incidents.

        Returns:
            List of (incident, distance) tuples
        """
        with torch.no_grad():
            combined, _, _ = self.encoder.encode_incident(
                node_features, edge_index, affected_mask, time_series
            )

            # Apply learned distance metric transformation
            transformed = self.encoder.distance_metric(combined)
            query_emb = transformed.cpu().numpy()

            results = self.vector_db.search(query_emb, top_k)

        return results

    def format_retrieval_context(
        self,
        retrieved: List[Tuple[IncidentRecord, float]],
        max_incidents: int = 5
    ) -> str:
        """
        Format retrieved incidents as context for LLM.

        Returns:
            Formatted string describing similar historical incidents
        """
        if not retrieved:
            return "No similar historical incidents found."

        parts = ["[SIMILAR HISTORICAL INCIDENTS]"]

        for i, (incident, distance) in enumerate(retrieved[:max_incidents]):
            parts.append(f"\n--- Incident {i+1} (similarity: {1/(1+distance):.3f}) ---")
            parts.append(f"ID: {incident.incident_id}")
            parts.append(f"Affected Services: {', '.join(incident.affected_services)}")
            parts.append(f"Root Cause: {incident.root_cause}")
            parts.append(f"Symptoms: {', '.join(incident.symptoms)}")
            parts.append(f"Resolution: {incident.resolution}")

        return "\n".join(parts)

    def save(self, path: str) -> None:
        """Save retriever state."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save model weights
        torch.save(self.encoder.state_dict(), path / "encoder.pt")

        # Save vector database
        self.vector_db.save(str(path / "vector_db"))

    def load(self, path: str) -> None:
        """Load retriever state."""
        path = Path(path)

        # Load model weights
        self.encoder.load_state_dict(torch.load(path / "encoder.pt"))

        # Load vector database
        self.vector_db.load(str(path / "vector_db"))
