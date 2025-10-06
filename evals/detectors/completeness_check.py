import re
from typing import Dict, Optional
from .base import BaseMetric

class CompletenessMetric(BaseMetric):
    @property
    def name(self) -> str:
        return "completeness_check"

    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.min_ratio = self.config.get("min_ratio", 0.15)
        self.max_ratio = self.config.get("max_ratio", 1.0)

    def check_abrupt_ending(self, note: str) -> bool:
        note_trimmed = note.strip()
        if not note_trimmed:
            return True
        if not re.search(r'[.!?]$', note_trimmed):
            last_part = note_trimmed.split('.')[-1]
            if len(last_part.split()) > 10:
                return True
        return False

    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> Dict:
        issues = []
        transcript_word_count = len(transcript.split())
        note_word_count = len(note.split())
        
        if transcript_word_count > 0:
            ratio = note_word_count / transcript_word_count
        else:
            ratio = 0
        
        if ratio < self.min_ratio:
            issues.append(f'Note too short ({ratio:.1%} of transcript)')
        elif ratio > self.max_ratio:
            issues.append(f'Note too long ({ratio:.1%} of transcript)')
        
        if self.check_abrupt_ending(note):
            issues.append('Note appears truncated')
        
        if not issues:
            score = 1.0
        elif 'truncated' in ' '.join(issues).lower() or ratio < 0.1:
            score = 0.0
        elif len(issues) > 1:
            score = 0.5
        else:
            score = 0.7
        
        explanation = "; ".join(issues) if issues else "Note length appears appropriate"
        
        return {
            "detector": self.name,
            "score": score,
            "explanation": explanation,
            "flag": "incomplete_note" if score == 0.0 else None,
            "word_count_ratio": ratio,
        }