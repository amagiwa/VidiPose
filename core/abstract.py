"""
Abstract base classes for pose conversion.
"""
from abc import ABC, abstractmethod

class PoseConverter(ABC):
    """
    Abstract base class for converting pose data into various formats.
    Designed to be extended for other body models (e.g. MotionBERT) in the future.
    """

    @abstractmethod
    def to_glb(self, pose_data) -> bytes:
        """Returns GLB binary for 3D viewer."""
        pass

    @abstractmethod
    def to_bvh(self, pose_data) -> str:
        """Returns BVH text for retargeting."""
        pass

    @abstractmethod
    def to_vrm_rotations(self, pose_data) -> dict:
        """Returns rotation data (JSON-compatible dict) for Web/VRM display."""
        pass
