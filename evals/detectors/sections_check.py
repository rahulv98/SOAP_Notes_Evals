import re
from typing import Dict, Optional
from .base import BaseMetric

class SectionsCheckMetric(BaseMetric):
    """
    Checks for presence and structure of SOAP (Subjective, Objective, Assessment, Plan) sections.
    Flags missing sections or sections that appear in incorrect order.
    """
    
    DEFAULT_SECTIONS = [
        ("S", "Subjective"),
        ("O", "Objective"),
        ("A", "Assessment"),
        ("P", "Plan"),
    ]

    @property
    def name(self) -> str:
        return "sections_check"

    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.sections = self.config.get("sections", self.DEFAULT_SECTIONS)

    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> Dict:
        """
        Check SOAP sections in the note.
        
        Args:
            transcript: Original transcript (not used for this check)
            note: Generated clinical note
            meta: Optional metadata
            
        Returns:
            Dictionary with detection results
        """
        # Create regex patterns for each section
        header_patterns = [
            (short, long, re.compile(rf'(?:^|\n)\s*{short}\s*:?\s*$|(?:^|\n)\s*{long}\s*:?\s*$', re.IGNORECASE | re.MULTILINE))
            for short, long in self.sections
        ]
        
        found = []
        missing = []
        positions = {}
        
        # Check which sections are present
        for short, long, pat in header_patterns:
            match = pat.search(note)
            if match:
                found.append(short)
                positions[short] = match.start()
            else:
                missing.append(short)
        
        # Determine actual order of found sections
        found_order = sorted([(s, positions[s]) for s in found], key=lambda x: x[1])
        found_order_labels = [s for s, _ in found_order]
        
        # Check if found sections are in canonical order
        canonical_order = [s for s, _ in self.sections if s in found]
        in_order = found_order_labels == canonical_order
        
        # Calculate score (1.0 = perfect, 0.0 = all missing or wrong order)
        score = 0.0
        if len(self.sections) > 0:
            # Base score from found sections
            found_ratio = len(found) / len(self.sections)
            # Penalty for wrong order
            order_bonus = 0.2 if in_order else 0.0
            score = min(1.0, found_ratio * 0.8 + order_bonus)
        
        # Create explanation
        if missing and not in_order:
            explanation = f"Missing sections: {', '.join(missing)}. Sections not in correct order: {', '.join(found_order_labels)}"
        elif missing:
            explanation = f"Missing sections: {', '.join(missing)}"
        elif not in_order:
            explanation = f"Sections not in correct order: {', '.join(found_order_labels)} (expected: {', '.join(canonical_order)})"
        else:
            explanation = "All sections present and in correct order"
        
        return {
            "detector": self.name,
            "score": score,
            "explanation": explanation,
            "flag": "missing_section" if missing else ("wrong_order" if not in_order else None),
            "found": found,
            "missing": missing,
            "found_order": found_order_labels,
            "in_order": in_order,
        }
