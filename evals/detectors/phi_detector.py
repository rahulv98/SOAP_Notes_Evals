import re
from typing import Dict, Optional, List, Tuple
from .base import BaseMetric

class PHIDetectorMetric(BaseMetric):
    @property
    def name(self) -> str:
        return "phi_detector"

    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.phi_patterns = {
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'phone': r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'zip': r'\b\d{5}(?:-\d{4})?\b',
            'street_address': r'\b\d+\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct)\b',
        }

    def detect_phi(self, text: str) -> Dict[str, List[Tuple[str, int]]]:
        detections = {}
        for phi_type, pattern in self.phi_patterns.items():
            matches = []
            for match in re.finditer(pattern, text, re.IGNORECASE):
                matches.append((match.group(0), match.start()))
            if matches:
                detections[phi_type] = matches
        return detections

    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> Dict:
        phi_detections = self.detect_phi(note)
        total_phi = sum(len(matches) for matches in phi_detections.values())
        
        critical_phi = {'ssn', 'phone', 'email'}
        has_critical = any(phi_type in phi_detections for phi_type in critical_phi)
        
        if total_phi == 0:
            score = 1.0
        elif has_critical:
            score = 0.0
        else:
            score = 0.5
        
        if phi_detections:
            phi_summary = [f"{phi_type}: {len(matches)}" for phi_type, matches in phi_detections.items()]
            explanation = f"PHI detected: {', '.join(phi_summary)}"
        else:
            explanation = "No PHI detected"
        
        return {
            "detector": self.name,
            "score": score,
            "explanation": explanation,
            "flag": "phi_exposure" if total_phi > 0 else None,
            "total_phi_count": total_phi,
            "has_critical_phi": has_critical,
        }
