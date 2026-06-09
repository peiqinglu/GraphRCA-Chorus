"""
Autonomous Agent Design with Llama-3 for GraphRCA-Chorus

This module implements individual agents powered by fine-tuned Llama-3-8B models.
Each agent operates as an independent reasoning entity with belief revision
mechanisms inspired by probabilistic graphical models.

Key components:
- Graph-to-text serialization for prompt engineering
- Belief distribution maintenance over potential root causes
- Message passing between agents
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from typing import Dict, List, Optional, Tuple, Any
import json
import re


class GraphToTextSerializer:
    """
    Serializes graph structures into natural language prompts for Llama-3.

    Prompt(v) = Desc(v) ⊕ Neighbors(v) ⊕ PathContext(v) ⊕ History(v)

    This preserves topological properties while remaining interpretable
    by the language model.
    """

    def __init__(self, max_neighbors: int = 10, max_paths: int = 5):
        self.max_neighbors = max_neighbors
        self.max_paths = max_paths

    def serialize_node(
        self,
        node_id: str,
        node_attrs: Dict[str, Any],
        neighbors: List[Dict[str, Any]],
        paths: List[List[str]],
        history: List[Dict[str, Any]]
    ) -> str:
        """
        Create structured text representation of a node and its context.

        Args:
            node_id: Unique identifier for the node (service name)
            node_attrs: Node attributes (type, metrics, status)
            neighbors: List of neighbor information
            paths: Critical paths through this node
            history: Historical behavior patterns

        Returns:
            Serialized text representation
        """
        parts = []

        # Description component
        desc = self._serialize_description(node_id, node_attrs)
        parts.append(f"[SERVICE DESCRIPTION]\n{desc}")

        # Neighbors component
        neighbor_text = self._serialize_neighbors(neighbors)
        parts.append(f"\n[CONNECTED SERVICES]\n{neighbor_text}")

        # Path context component
        path_text = self._serialize_paths(paths)
        parts.append(f"\n[CRITICAL PATHS]\n{path_text}")

        # History component
        history_text = self._serialize_history(history)
        parts.append(f"\n[HISTORICAL PATTERNS]\n{history_text}")

        return "\n".join(parts)

    def _serialize_description(
        self,
        node_id: str,
        attrs: Dict[str, Any]
    ) -> str:
        """Serialize node description."""
        lines = [f"Service: {node_id}"]

        if 'type' in attrs:
            lines.append(f"Type: {attrs['type']}")

        if 'status' in attrs:
            lines.append(f"Current Status: {attrs['status']}")

        if 'metrics' in attrs:
            metrics = attrs['metrics']
            lines.append("Current Metrics:")
            for metric_name, value in metrics.items():
                lines.append(f"  - {metric_name}: {value}")

        if 'anomaly_score' in attrs:
            lines.append(f"Anomaly Score: {attrs['anomaly_score']:.3f}")

        return "\n".join(lines)

    def _serialize_neighbors(
        self,
        neighbors: List[Dict[str, Any]]
    ) -> str:
        """Serialize neighbor information."""
        if not neighbors:
            return "No connected services."

        lines = []
        for i, neighbor in enumerate(neighbors[:self.max_neighbors]):
            edge_type = neighbor.get('edge_type', 'calls')
            direction = neighbor.get('direction', 'outgoing')
            status = neighbor.get('status', 'unknown')

            arrow = "->" if direction == 'outgoing' else "<-"
            lines.append(
                f"  {i+1}. {arrow} {neighbor['id']} "
                f"({edge_type}, status: {status})"
            )

        if len(neighbors) > self.max_neighbors:
            lines.append(f"  ... and {len(neighbors) - self.max_neighbors} more")

        return "\n".join(lines)

    def _serialize_paths(self, paths: List[List[str]]) -> str:
        """Serialize critical paths."""
        if not paths:
            return "No critical paths identified."

        lines = []
        for i, path in enumerate(paths[:self.max_paths]):
            path_str = " -> ".join(path)
            lines.append(f"  Path {i+1}: {path_str}")

        return "\n".join(lines)

    def _serialize_history(
        self,
        history: List[Dict[str, Any]]
    ) -> str:
        """Serialize historical patterns."""
        if not history:
            return "No historical patterns available."

        lines = []
        for event in history[-5:]:  # Last 5 events
            timestamp = event.get('timestamp', 'unknown')
            event_type = event.get('type', 'unknown')
            description = event.get('description', '')
            lines.append(f"  [{timestamp}] {event_type}: {description}")

        return "\n".join(lines)

    def serialize_graph_context(
        self,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        affected_nodes: List[str]
    ) -> str:
        """
        Serialize entire graph context for system-level reasoning.

        Args:
            nodes: List of all nodes with attributes
            edges: List of all edges
            affected_nodes: Nodes showing anomalous behavior

        Returns:
            System-level graph description
        """
        parts = []

        # System overview
        parts.append("[SYSTEM TOPOLOGY]")
        parts.append(f"Total services: {len(nodes)}")
        parts.append(f"Total connections: {len(edges)}")
        parts.append(f"Affected services: {', '.join(affected_nodes)}")

        # Edge summary
        parts.append("\n[CONNECTION SUMMARY]")
        edge_types = {}
        for edge in edges:
            etype = edge.get('type', 'unknown')
            edge_types[etype] = edge_types.get(etype, 0) + 1

        for etype, count in edge_types.items():
            parts.append(f"  - {etype}: {count} connections")

        # Affected nodes detail
        parts.append("\n[ANOMALOUS SERVICES]")
        for node in nodes:
            if node['id'] in affected_nodes:
                status = node.get('status', 'anomalous')
                score = node.get('anomaly_score', 0)
                parts.append(f"  - {node['id']}: {status} (score: {score:.3f})")

        return "\n".join(parts)


class BeliefDistribution:
    """
    Maintains belief distribution over potential root causes.

    Implements belief revision:
    b_i^{(t+1)}(c) = η · ψ_i(c) · ∏_{j∈N(i)} m_{j→i}^{(t)}(c)

    where ψ_i(c) is local evidence and m_{j→i} are neighbor messages.
    """

    def __init__(
        self,
        components: List[str],
        initial_uniform: bool = True
    ):
        self.components = components
        self.num_components = len(components)

        # Initialize belief distribution
        if initial_uniform:
            self.beliefs = {c: 1.0 / self.num_components for c in components}
        else:
            self.beliefs = {c: 0.0 for c in components}

        # Track received messages
        self.messages = {}  # {neighbor_id: {component: probability}}

    def update_local_evidence(
        self,
        evidence: Dict[str, float]
    ) -> None:
        """
        Update beliefs based on local evidence ψ_i(c).

        Args:
            evidence: Local evidence scores for each component
        """
        for component, score in evidence.items():
            if component in self.beliefs:
                self.beliefs[component] = score

    def receive_message(
        self,
        neighbor_id: str,
        message: Dict[str, float]
    ) -> None:
        """
        Receive belief message from neighboring agent.

        Args:
            neighbor_id: ID of the sending agent
            message: Belief distribution m_{j→i}(c) for each component
        """
        self.messages[neighbor_id] = message

    def update_beliefs(self) -> Dict[str, float]:
        """
        Update belief distribution using received messages.

        Implements: b_i^{(t+1)}(c) = η · ψ_i(c) · ∏_{j∈N(i)} m_{j→i}^{(t)}(c)

        Returns:
            Updated belief distribution
        """
        updated = {}

        for component in self.components:
            # Start with local belief (ψ_i(c))
            belief = self.beliefs.get(component, 1.0 / self.num_components)

            # Multiply by neighbor messages
            for neighbor_id, msg in self.messages.items():
                neighbor_belief = msg.get(component, 1.0 / self.num_components)
                belief *= neighbor_belief

            updated[component] = belief

        # Normalize (η)
        total = sum(updated.values())
        if total > 0:
            for component in updated:
                updated[component] /= total

        self.beliefs = updated
        return updated

    def get_top_k_beliefs(self, k: int = 5) -> List[Tuple[str, float]]:
        """Get top-k components by belief probability."""
        sorted_beliefs = sorted(
            self.beliefs.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_beliefs[:k]

    def create_message(self) -> Dict[str, float]:
        """Create message to send to neighbors."""
        return dict(self.beliefs)


class LlamaAgent(nn.Module):
    """
    Individual agent powered by Llama-3-8B with LoRA fine-tuning.

    Each agent specializes in a specific data modality:
    - Metrics agent: Analyzes time-series metrics
    - Logs agent: Processes log messages
    - Traces agent: Analyzes distributed traces
    - Topology agent: Focuses on service dependencies
    - Coordinator agent: Synthesizes information
    """

    def __init__(
        self,
        agent_id: str,
        agent_type: str,
        model_name: str = "meta-llama/Meta-Llama-3-8B",
        lora_config: Optional[Dict] = None,
        device: str = "cuda"
    ):
        super().__init__()

        self.agent_id = agent_id
        self.agent_type = agent_type
        self.device = device

        # Serializer for graph-to-text conversion
        self.serializer = GraphToTextSerializer()

        # Belief distribution
        self.belief_dist = None

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model with quantization for efficiency
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_8bit=True
        )

        # Apply LoRA if config provided
        if lora_config:
            self._apply_lora(lora_config)

        # Agent-specific system prompt
        self.system_prompt = self._get_system_prompt()

    def _apply_lora(self, config: Dict) -> None:
        """Apply LoRA adaptation to the model."""
        lora_cfg = LoraConfig(
            r=config.get('r', 32),
            lora_alpha=config.get('lora_alpha', 64),
            lora_dropout=config.get('lora_dropout', 0.1),
            target_modules=config.get(
                'target_modules',
                ["q_proj", "v_proj", "k_proj", "o_proj"]
            ),
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.model = get_peft_model(self.model, lora_cfg)

    def _get_system_prompt(self) -> str:
        """Get agent-type-specific system prompt."""
        prompts = {
            "metrics": """You are a Metrics Analysis Agent specialized in analyzing time-series metrics from microservices.
Your role is to:
1. Identify anomalous metric patterns (latency spikes, error rate increases, resource exhaustion)
2. Correlate metric anomalies across services
3. Estimate the probability that each service is the root cause based on metric evidence
4. Provide confidence scores for your analysis

Always structure your response as JSON with the following format:
{"analysis": "your analysis", "root_cause_candidates": [{"service": "name", "probability": 0.X, "evidence": "description"}]}""",

            "logs": """You are a Log Analysis Agent specialized in analyzing log messages from microservices.
Your role is to:
1. Identify error patterns and exception traces
2. Extract causal relationships from log sequences
3. Correlate log events across services
4. Estimate root cause probability based on log evidence

Always structure your response as JSON with the following format:
{"analysis": "your analysis", "root_cause_candidates": [{"service": "name", "probability": 0.X, "evidence": "description"}]}""",

            "traces": """You are a Trace Analysis Agent specialized in analyzing distributed traces.
Your role is to:
1. Identify abnormal trace patterns and latency distributions
2. Detect failure propagation paths
3. Analyze service call chains for anomalies
4. Estimate root cause probability based on trace evidence

Always structure your response as JSON with the following format:
{"analysis": "your analysis", "root_cause_candidates": [{"service": "name", "probability": 0.X, "evidence": "description"}]}""",

            "topology": """You are a Topology Analysis Agent specialized in service dependency analysis.
Your role is to:
1. Analyze service dependency graphs
2. Identify critical paths and single points of failure
3. Detect topology changes and their impact
4. Estimate root cause probability based on structural analysis

Always structure your response as JSON with the following format:
{"analysis": "your analysis", "root_cause_candidates": [{"service": "name", "probability": 0.X, "evidence": "description"}]}""",

            "coordinator": """You are a Coordinator Agent that synthesizes insights from other agents.
Your role is to:
1. Integrate evidence from metrics, logs, traces, and topology agents
2. Resolve conflicting hypotheses
3. Produce final root cause ranking
4. Provide actionable recommendations

Always structure your response as JSON with the following format:
{"final_analysis": "synthesis", "root_cause_ranking": [{"service": "name", "probability": 0.X, "combined_evidence": "description"}], "recommendations": ["action1", "action2"]}"""
        }

        return prompts.get(self.agent_type, prompts["metrics"])

    def initialize_beliefs(self, components: List[str]) -> None:
        """Initialize belief distribution over components."""
        self.belief_dist = BeliefDistribution(components)

    def generate_prompt(
        self,
        node_context: str,
        graph_context: str,
        query: str
    ) -> str:
        """
        Generate full prompt for LLM inference.

        Args:
            node_context: Serialized node information
            graph_context: Serialized graph context
            query: Specific question or task

        Returns:
            Complete prompt string
        """
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{self.system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{graph_context}

{node_context}

{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        return prompt

    @torch.no_grad()
    def analyze(
        self,
        node_context: str,
        graph_context: str,
        query: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """
        Perform analysis using the LLM.

        Args:
            node_context: Serialized node information
            graph_context: Serialized graph context
            query: Analysis query
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Parsed analysis result
        """
        prompt = self.generate_prompt(node_context, graph_context, query)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id
        )

        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        # Parse JSON response
        try:
            result = self._parse_json_response(response)
        except json.JSONDecodeError:
            result = {"raw_response": response, "parse_error": True}

        return result

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Extract and parse JSON from response."""
        # Find JSON in response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        raise json.JSONDecodeError("No JSON found", response, 0)

    def update_beliefs_from_analysis(
        self,
        analysis: Dict[str, Any]
    ) -> None:
        """Update belief distribution based on analysis results."""
        if self.belief_dist is None:
            return

        candidates = analysis.get('root_cause_candidates', [])
        evidence = {}

        for candidate in candidates:
            service = candidate.get('service', '')
            prob = candidate.get('probability', 0.0)
            if service:
                evidence[service] = prob

        self.belief_dist.update_local_evidence(evidence)

    def receive_neighbor_message(
        self,
        neighbor_id: str,
        message: Dict[str, float]
    ) -> None:
        """Receive message from neighboring agent."""
        if self.belief_dist:
            self.belief_dist.receive_message(neighbor_id, message)

    def update_and_broadcast(self) -> Dict[str, float]:
        """Update beliefs and create message for neighbors."""
        if self.belief_dist:
            self.belief_dist.update_beliefs()
            return self.belief_dist.create_message()
        return {}

    def get_current_beliefs(self) -> Dict[str, float]:
        """Get current belief distribution."""
        if self.belief_dist:
            return dict(self.belief_dist.beliefs)
        return {}


class MultiAgentSystem(nn.Module):
    """
    Multi-agent system with choreographed communication.

    Manages multiple LlamaAgent instances and coordinates their
    belief propagation without central orchestration.
    """

    def __init__(
        self,
        agent_configs: List[Dict[str, Any]],
        model_name: str = "meta-llama/Meta-Llama-3-8B",
        lora_config: Optional[Dict] = None
    ):
        super().__init__()

        self.agents = nn.ModuleDict()
        self.agent_graph = {}  # Agent connectivity

        # Create agents
        for config in agent_configs:
            agent_id = config['id']
            agent_type = config['type']
            neighbors = config.get('neighbors', [])

            agent = LlamaAgent(
                agent_id=agent_id,
                agent_type=agent_type,
                model_name=model_name,
                lora_config=lora_config
            )
            self.agents[agent_id] = agent
            self.agent_graph[agent_id] = neighbors

    def initialize_all_beliefs(self, components: List[str]) -> None:
        """Initialize beliefs for all agents."""
        for agent in self.agents.values():
            agent.initialize_beliefs(components)

    def run_belief_propagation(
        self,
        max_iterations: int = 10,
        convergence_threshold: float = 0.01
    ) -> Dict[str, Dict[str, float]]:
        """
        Run belief propagation across all agents.

        Returns:
            Final belief distributions for all agents
        """
        prev_beliefs = {}

        for iteration in range(max_iterations):
            # Collect messages from all agents
            messages = {}
            for agent_id, agent in self.agents.items():
                messages[agent_id] = agent.update_and_broadcast()

            # Distribute messages to neighbors
            for agent_id, agent in self.agents.items():
                for neighbor_id in self.agent_graph[agent_id]:
                    if neighbor_id in messages:
                        agent.receive_neighbor_message(
                            neighbor_id,
                            messages[neighbor_id]
                        )

            # Check convergence
            current_beliefs = {
                aid: agent.get_current_beliefs()
                for aid, agent in self.agents.items()
            }

            if prev_beliefs:
                max_diff = 0
                for agent_id in current_beliefs:
                    for component in current_beliefs[agent_id]:
                        prev_val = prev_beliefs[agent_id].get(component, 0)
                        curr_val = current_beliefs[agent_id][component]
                        max_diff = max(max_diff, abs(curr_val - prev_val))

                if max_diff < convergence_threshold:
                    break

            prev_beliefs = current_beliefs

        return current_beliefs

    def get_consensus_ranking(self) -> List[Tuple[str, float]]:
        """
        Get consensus root cause ranking across all agents.

        Returns:
            Sorted list of (component, probability) tuples
        """
        aggregated = {}

        for agent in self.agents.values():
            beliefs = agent.get_current_beliefs()
            for component, prob in beliefs.items():
                if component not in aggregated:
                    aggregated[component] = []
                aggregated[component].append(prob)

        # Average beliefs across agents
        final = {}
        for component, probs in aggregated.items():
            final[component] = sum(probs) / len(probs)

        # Sort by probability
        ranked = sorted(final.items(), key=lambda x: x[1], reverse=True)

        return ranked
