from .history_encoder import (
    ItemTransformerHistoryEncoder,
    build_history_encoder,
    encoder_state_sha256,
)
from .decoder import decoder_state_sha256

__all__ = [
    "FairItemEvaluator",
    "FairTrainer",
    "ItemTransformerHistoryEncoder",
    "build_history_encoder",
    "encoder_state_sha256",
    "decoder_state_sha256",
]


def __getattr__(name):
    if name == "FairItemEvaluator":
        from .evaluator import FairItemEvaluator

        return FairItemEvaluator
    if name == "FairTrainer":
        from .trainer import FairTrainer

        return FairTrainer
    raise AttributeError(name)
