"""
Baseline Models Package for GraphRCA-Chorus

Contains implementations of baseline methods for comparison:
- MicroRCA: PageRank-based analysis
- CausalRCA: Causal inference approach
- CloudRanger: Random walk with restart
- RCACopilot: GPT-4 based analysis
- TraceRCA: Distributed trace analysis
- LogParser-RCA: Log pattern analysis
"""

from .microrca import MicroRCA, train_microrca
from .causalrca import CausalRCA, train_causalrca
from .cloudranger import CloudRanger, train_cloudranger
from .rcacopilot import RCACopilot, RCACopilotNeuralWrapper, train_rcacopilot
from .tracerca import TraceRCA, train_tracerca
from .logparserrca import LogPatternRCA, LogParser, train_logparserrca

__all__ = [
    # Models
    'MicroRCA',
    'CausalRCA',
    'CloudRanger',
    'RCACopilot',
    'RCACopilotNeuralWrapper',
    'TraceRCA',
    'LogPatternRCA',
    'LogParser',

    # Training functions
    'train_microrca',
    'train_causalrca',
    'train_cloudranger',
    'train_rcacopilot',
    'train_tracerca',
    'train_logparserrca'
]
