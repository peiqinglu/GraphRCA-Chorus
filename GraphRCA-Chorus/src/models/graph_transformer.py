"""
Graph-Transformer Backbone Module for GraphRCA-Chorus

This module implements the unified graph-transformer that processes heterogeneous
observability data (metrics, logs, traces) as interconnected graph structures.

Key components:
- Residual Graph Attention with edge features
- Multi-head attention across graph neighborhoods
- Temporal and causal edge encoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from typing import Optional, Tuple, Dict
import math


class EdgeFeatureEncoder(nn.Module):
    """
    Encodes edge features including relationship types:
    - Synchronous call
    - Asynchronous message
    - Shared resource access
    - Temporal dependency
    - Causal relationship
    """

    def __init__(self, num_edge_types: int, edge_dim: int):
        super().__init__()
        self.edge_type_embedding = nn.Embedding(num_edge_types, edge_dim)
        self.edge_weight_proj = nn.Linear(1, edge_dim)
        self.edge_time_proj = nn.Linear(1, edge_dim)
        self.combine = nn.Linear(edge_dim * 3, edge_dim)

    def forward(
        self,
        edge_type: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        edge_time: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode edge features into a unified representation.

        Args:
            edge_type: Edge type indices [E]
            edge_weight: Optional edge weights [E, 1]
            edge_time: Optional temporal information [E, 1]

        Returns:
            Edge features [E, edge_dim]
        """
        type_emb = self.edge_type_embedding(edge_type)

        if edge_weight is not None:
            weight_emb = self.edge_weight_proj(edge_weight)
        else:
            weight_emb = torch.zeros_like(type_emb)

        if edge_time is not None:
            time_emb = self.edge_time_proj(edge_time)
        else:
            time_emb = torch.zeros_like(type_emb)

        combined = torch.cat([type_emb, weight_emb, time_emb], dim=-1)
        return self.combine(combined)


class ResidualGraphAttention(MessagePassing):
    """
    Residual Graph Attention Layer with Edge Features.

    Implements the attention mechanism:
    h_i^{(l+1)} = h_i^{(l)} + σ(Σ_{j∈N(i)} α_{ij}^{(l)} W_v^{(l)} h_j^{(l)})

    where:
    α_{ij} = softmax((W_q h_i)^T (W_k h_j) / √d_k + e_{ij})

    The edge features e_{ij} encode relationship types for distinguishing
    different interaction patterns.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        edge_dim: int = 64,
        dropout: float = 0.1,
        use_edge_features: bool = True
    ):
        super().__init__(aggr='add', node_dim=0)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.edge_dim = edge_dim
        self.use_edge_features = use_edge_features
        self.head_dim = out_channels // heads
        self.scale = math.sqrt(self.head_dim)

        # Query, Key, Value projections
        self.W_q = nn.Linear(in_channels, out_channels)
        self.W_k = nn.Linear(in_channels, out_channels)
        self.W_v = nn.Linear(in_channels, out_channels)

        # Edge feature projection
        if use_edge_features:
            self.edge_proj = nn.Linear(edge_dim, heads)

        # Output projection
        self.out_proj = nn.Linear(out_channels, out_channels)

        # Dropout and normalization
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_channels)

        # Residual projection if dimensions don't match
        self.residual_proj = None
        if in_channels != out_channels:
            self.residual_proj = nn.Linear(in_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with residual connection.

        Args:
            x: Node features [N, in_channels]
            edge_index: Graph connectivity [2, E]
            edge_attr: Edge features [E, edge_dim]

        Returns:
            Updated node features [N, out_channels]
        """
        # Compute Q, K, V
        Q = self.W_q(x).view(-1, self.heads, self.head_dim)
        K = self.W_k(x).view(-1, self.heads, self.head_dim)
        V = self.W_v(x).view(-1, self.heads, self.head_dim)

        # Message passing
        out = self.propagate(
            edge_index,
            Q=Q, K=K, V=V,
            edge_attr=edge_attr,
            size=None
        )

        # Reshape and project
        out = out.view(-1, self.out_channels)
        out = self.out_proj(out)
        out = self.dropout(out)

        # Residual connection
        if self.residual_proj is not None:
            residual = self.residual_proj(x)
        else:
            residual = x

        # Apply residual and normalization
        out = self.layer_norm(residual + out)

        return out

    def message(
        self,
        Q_i: torch.Tensor,
        K_j: torch.Tensor,
        V_j: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        size_i: Optional[int]
    ) -> torch.Tensor:
        """
        Compute attention-weighted messages.
        """
        # Compute attention scores
        attn = (Q_i * K_j).sum(dim=-1) / self.scale  # [E, heads]

        # Add edge features to attention
        if self.use_edge_features and edge_attr is not None:
            edge_bias = self.edge_proj(edge_attr)  # [E, heads]
            attn = attn + edge_bias

        # Softmax over neighbors
        attn = softmax(attn, index, ptr, size_i)
        attn = self.dropout(attn)

        # Weight values by attention
        out = V_j * attn.unsqueeze(-1)  # [E, heads, head_dim]

        return out


class GraphTransformerLayer(nn.Module):
    """
    Full Graph Transformer Layer with attention and feed-forward network.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        edge_dim: int = 64,
        dropout: float = 0.1,
        ff_dim: Optional[int] = None,
        use_edge_features: bool = True
    ):
        super().__init__()

        if ff_dim is None:
            ff_dim = hidden_dim * 4

        # Graph attention
        self.attention = ResidualGraphAttention(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            use_edge_features=use_edge_features
        )

        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        self.ff_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through attention and FFN.
        """
        # Graph attention with residual
        x = self.attention(x, edge_index, edge_attr)

        # FFN with residual
        x = self.ff_norm(x + self.ff(x))

        return x


class TemporalTransformer(nn.Module):
    """
    Temporal Transformer for encoding time-series dynamics.

    Used for creating temporal embeddings:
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

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Positional encoding
        self.pos_encoding = nn.Parameter(
            self._create_sinusoidal_encoding(max_seq_len, hidden_dim)
        )

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # Pooling layer
        self.pool = nn.AdaptiveAvgPool1d(1)

    def _create_sinusoidal_encoding(
        self,
        max_len: int,
        hidden_dim: int
    ) -> torch.Tensor:
        """Create sinusoidal positional encoding."""
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2) * (-math.log(10000.0) / hidden_dim)
        )
        pe = torch.zeros(max_len, hidden_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(
        self,
        x: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode temporal sequence.

        Args:
            x: Input features [B, T, input_dim]
            timestamps: Optional time indices [B, T]
            mask: Optional attention mask [B, T]

        Returns:
            Temporal embedding [B, hidden_dim]
        """
        batch_size, seq_len, _ = x.shape

        # Project input
        x = self.input_proj(x)

        # Add positional encoding
        if timestamps is not None:
            # Use actual timestamps for encoding
            pos_emb = self.pos_encoding[:, timestamps.long(), :]
        else:
            pos_emb = self.pos_encoding[:, :seq_len, :]

        x = x + pos_emb.expand(batch_size, -1, -1)

        # Apply transformer
        x = self.transformer(x, src_key_padding_mask=mask)

        # Pool to get single embedding
        x = x.transpose(1, 2)  # [B, hidden_dim, T]
        x = self.pool(x).squeeze(-1)  # [B, hidden_dim]

        return x


class GraphPool(nn.Module):
    """
    Graph Pooling layer for creating structural embeddings.

    e_struct = GraphPool({h_v^{(L)} : v ∈ V_affected})
    """

    def __init__(self, hidden_dim: int, pooling_type: str = 'attention'):
        super().__init__()
        self.pooling_type = pooling_type
        self.hidden_dim = hidden_dim

        if pooling_type == 'attention':
            self.attn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1)
            )

    def forward(
        self,
        x: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Pool node features to graph-level embedding.

        Args:
            x: Node features [N, hidden_dim]
            batch: Batch indices [N]

        Returns:
            Graph embedding [B, hidden_dim] or [1, hidden_dim] if no batch
        """
        if self.pooling_type == 'mean':
            if batch is None:
                return x.mean(dim=0, keepdim=True)
            else:
                from torch_geometric.nn import global_mean_pool
                return global_mean_pool(x, batch)

        elif self.pooling_type == 'attention':
            attn_weights = self.attn(x)  # [N, 1]
            attn_weights = F.softmax(attn_weights, dim=0)

            if batch is None:
                return (x * attn_weights).sum(dim=0, keepdim=True)
            else:
                from torch_geometric.nn import global_add_pool
                return global_add_pool(x * attn_weights, batch)

        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")


class UnifiedGraphTransformer(nn.Module):
    """
    Unified Graph-Transformer Backbone for GraphRCA-Chorus.

    Processes the unified graph:
    G_unified = ∪_{t∈T} G_t^m ∪ G_t^l ∪ G_t^tr

    where G_t^m, G_t^l, G_t^tr represent metric, log, and trace subgraphs.
    """

    def __init__(
        self,
        node_input_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        edge_dim: int = 64,
        num_edge_types: int = 5,
        dropout: float = 0.1,
        use_edge_features: bool = True
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Node feature projection
        self.node_proj = nn.Linear(node_input_dim, hidden_dim)

        # Edge feature encoder
        self.edge_encoder = EdgeFeatureEncoder(num_edge_types, edge_dim)

        # Graph transformer layers
        self.layers = nn.ModuleList([
            GraphTransformerLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                edge_dim=edge_dim,
                dropout=dropout,
                use_edge_features=use_edge_features
            )
            for _ in range(num_layers)
        ])

        # Temporal transformer for time-series
        self.temporal_transformer = TemporalTransformer(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # Graph pooling
        self.graph_pool = GraphPool(hidden_dim, pooling_type='attention')

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        edge_time: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        temporal_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Process unified graph through transformer backbone.

        Args:
            x: Node features [N, node_input_dim]
            edge_index: Graph connectivity [2, E]
            edge_type: Edge type indices [E]
            edge_weight: Optional edge weights [E, 1]
            edge_time: Optional temporal info [E, 1]
            batch: Optional batch indices [N]
            temporal_features: Optional temporal sequence [B, T, hidden_dim]

        Returns:
            Dictionary containing:
            - node_embeddings: [N, hidden_dim]
            - graph_embedding: [B, hidden_dim]
            - temporal_embedding: [B, hidden_dim] (if temporal_features provided)
        """
        # Project node features
        h = self.node_proj(x)

        # Encode edge features
        edge_attr = self.edge_encoder(edge_type, edge_weight, edge_time)

        # Apply graph transformer layers
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        # Get graph-level embedding
        graph_emb = self.graph_pool(h, batch)

        # Output projection
        h = self.output_proj(h)

        result = {
            'node_embeddings': h,
            'graph_embedding': graph_emb
        }

        # Process temporal features if provided
        if temporal_features is not None:
            temp_emb = self.temporal_transformer(temporal_features)
            result['temporal_embedding'] = temp_emb

        return result

    def get_incident_embedding(
        self,
        node_embeddings: torch.Tensor,
        temporal_embedding: torch.Tensor,
        lambda_weight: float = 0.5
    ) -> torch.Tensor:
        """
        Create dual incident embedding combining structural and temporal info.

        e_incident = λ * e_struct + (1-λ) * e_temp

        Args:
            node_embeddings: Structural embeddings [N, hidden_dim]
            temporal_embedding: Temporal embedding [B, hidden_dim]
            lambda_weight: Balance weight

        Returns:
            Combined incident embedding [B, hidden_dim]
        """
        # Get structural embedding via pooling
        struct_emb = self.graph_pool(node_embeddings)

        # Combine embeddings
        incident_emb = lambda_weight * struct_emb + (1 - lambda_weight) * temporal_embedding

        return incident_emb
