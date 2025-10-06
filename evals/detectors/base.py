"""
Base class for all evaluation metrics/detectors.
"""
from typing import Optional, Dict

class BaseMetric:
    """
    Base class for all evaluation metrics/detectors.
    All detectors must implement the run() method.
    """
    
    @property
    def name(self) -> str:
        """Return the name of this metric. Override in subclasses."""
        return self.__class__.__name__.replace("Metric", "").lower()
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the metric with optional configuration.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
    
    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> dict:
        """
        Run the metric on a transcript-note pair.
        
        Args:
            transcript: The original transcript text
            note: The generated clinical note text
            meta: Optional metadata dictionary
            
        Returns:
            Dictionary with keys:
                - detector: Name of the detector
                - score: Float between 0.0 and 1.0 (1.0 = perfect)
                - explanation: Human-readable explanation
                - flag: Optional flag name for critical issues
                - Additional detector-specific fields
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement run() method")

