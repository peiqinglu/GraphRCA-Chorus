"""
Model package initialization for GraphRCA-Chorus
"""

from .graph_transformer import (
    UnifiedGraphTransformer,
    ResidualGraphAttention,
    GraphTransformerLayer,
    TemporalTransformer,
    GraphPool,
    EdgeFeatureEncoder
)

from .llama_agent import (
    LlamaAgent,
    MultiAgentSystem,
    GraphToTextSerializer,
    BeliefDistribution
)

from .communication import (
    ChoreographedProtocol,
    CommunicationManager,
    MessageEncoder,
    MessageGate,
    MessageThrottler
)

from .consensus import (
    SelfOrganizingConsensus,
    ConsensusModule,
    ConsensusOptimizer,
    AdaptiveWeightManager
)

from .rag_retriever import (
    RAGRetriever,
    VectorDatabase,
    DualEmbeddingEncoder,
    IncidentRecord
)

from .contrastive import (
    GraphContrastiveLoss,
    AnomalyContrastiveLearner,
    InfoNCELoss,
    SemanticPreservingAugmentation
)

from .gru_refinement import (
    HypothesisRefiner,
    MultiSourceRefiner,
    IterativeRefinementGRU,
    ModifiedGRUCell
)

from .lora_adapter import (
    SharedTaskLoRALayer,
    LoRAManager,
    LoRAWrapper,
    LoRATrainer,
    AdaptiveRankScheduler,
    apply_lora_to_model,
    create_lora_config_for_llama
)

from .experience_replay import (
    PrioritizedReplayBuffer,
    DistributedReplaySystem,
    Experience,
    RelevanceCalculator
)

from .graphrca_chorus import (
    GraphRCAChorus,
    GraphRCAInference
)

__all__ = [
    # Graph Transformer
    'UnifiedGraphTransformer',
    'ResidualGraphAttention',
    'GraphTransformerLayer',
    'TemporalTransformer',
    'GraphPool',
    'EdgeFeatureEncoder',

    # Llama Agent
    'LlamaAgent',
    'MultiAgentSystem',
    'GraphToTextSerializer',
    'BeliefDistribution',

    # Communication
    'ChoreographedProtocol',
    'CommunicationManager',
    'MessageEncoder',
    'MessageGate',
    'MessageThrottler',

    # Consensus
    'SelfOrganizingConsensus',
    'ConsensusModule',
    'ConsensusOptimizer',
    'AdaptiveWeightManager',

    # RAG
    'RAGRetriever',
    'VectorDatabase',
    'DualEmbeddingEncoder',
    'IncidentRecord',

    # Contrastive
    'GraphContrastiveLoss',
    'AnomalyContrastiveLearner',
    'InfoNCELoss',
    'SemanticPreservingAugmentation',

    # GRU Refinement
    'HypothesisRefiner',
    'MultiSourceRefiner',
    'IterativeRefinementGRU',
    'ModifiedGRUCell',

    # LoRA
    'SharedTaskLoRALayer',
    'LoRAManager',
    'LoRAWrapper',
    'LoRATrainer',
    'AdaptiveRankScheduler',
    'apply_lora_to_model',
    'create_lora_config_for_llama',

    # Experience Replay
    'PrioritizedReplayBuffer',
    'DistributedReplaySystem',
    'Experience',
    'RelevanceCalculator',

    # Main Model
    'GraphRCAChorus',
    'GraphRCAInference',
]
