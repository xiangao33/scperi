"""Global pathway engine with separate construction, objectives and training schedule."""

from .architecture import NetworkInitialization
from .objectives import RouteObjectives
from .schedule import TrainingSchedule
from .lifecycle import ModelLifecycle


class TrainingEngine(NetworkInitialization, ModelLifecycle, RouteObjectives, TrainingSchedule):
    """Shared engine; state names remain compatible with existing tensor checkpoints."""
