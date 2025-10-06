import re
from typing import Dict, Optional, Set, Tuple
from .base import BaseMetric

class VitalsDetectorMetric(BaseMetric):
    """
    Vitals detector using heuristic pattern matching.
    
    Uses regex patterns to extract vital signs from clinical text.
    """
    
    @property
    def name(self) -> str:
        return "vitals_detector"
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.patterns = {
            'blood_pressure': [
                r'blood pressure\s*(?:of|is|was)?\s*(\d{2,3})/(\d{2,3})\s*(?:mmHg|mm Hg)?',
                r'(?:BP|B\.P\.?)\s*(?:of|is|was)?\s*(\d{2,3})/(\d{2,3})\s*(?:mmHg)?',
                r'(\d{2,3})/(\d{2,3})\s*(?:mmHg|mm Hg)',
            ],
            'heart_rate': [
                r'pulse\s*(?:of|is|was)?\s*(\d{2,3})\s*(?:bpm|beats per minute)?',
                r'heart rate\s*(?:of|is|was|like)?\s*(\d{2,3})\s*(?:bpm|beats per minute)?',
                r'(?:HR|H\.R\.?)\s*:?\s*(\d{2,3})\s*(?:bpm)?',
                r'(?:like|about|around)\s*(\d{2,3})\s*bpm',
            ],
            'temperature': [
                r'temperature\s*(?:of|is|was)?\s*(\d{2,3}(?:\.\d{1,2})?)\s*°?F',
                r'temperature\s*(?:of|is|was)?\s*(\d{2}(?:\.\d{1,2})?)\s*°?C',
                r'(?:temp|T)\s*:?\s*(\d{2,3}(?:\.\d{1,2})?)\s*(?:°F|F|degrees)',
                r'fever\s*(?:of|around|about)?\s*(\d{2,3}(?:\.\d{1,2})?)',
                r'(?:around|about)?\s*(\d{2,3}\.\d{1,2})\s*(?:,\s*I think)?',
            ],
            'respiratory_rate': [
                r'respiratory rate\s*(?:of|is|was)?\s*(\d{1,2})\s*(?:breaths per minute|/min|per minute)?',
                r'(?:RR|R\.R\.?)\s*:?\s*(\d{1,2})\s*(?:/min)?',
                r'(\d{1,2})\s*breaths per minute',
            ],
            'oxygen_saturation': [
                r'oxygen saturation\s*(?:of|is|was)?\s*(\d{2,3})\s*%?',
                r'(?:O2 sat|SpO2|O2)\s*:?\s*(\d{2,3})\s*%?',
                r'saturation\s*(?:of|is|was)?\s*(\d{2,3})\s*%',
            ],
            'weight': [
                r'(?:weight|wt|W)\s*:?\s*(\d{2,3}(?:\.\d{1,2})?)\s*(?:lbs?|pounds?)',
                r'(?:weight|wt|W)\s*:?\s*(\d{2,3}(?:\.\d{1,2})?)\s*(?:kg|kilograms?)',
                r'weighs?\s*(\d{2,3}(?:\.\d{1,2})?)\s*(?:lbs?|pounds?|kg)',
            ],
            'height': [
                r'(?:height|ht|H)\s*:?\s*(\d)\s*[\'′]\s*(\d{1,2})\s*[\"″]?',
                r'(?:height|ht|H)\s*:?\s*(\d{2,3})\s*(?:cm|centimeters?)',
                r'(\d)\s*[\'′]\s*(\d{1,2})\s*[\"″]\s*tall',
            ],
            'bmi': [
                r'(?:BMI|body mass index)\s*:?\s*(\d{2}(?:\.\d{1,2})?)',
            ],
        }
    
    def extract_vitals(self, text: str) -> Set[str]:
        vitals = set()
        text_lower = text.lower()
        
        for vital_type, patterns in self.patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text_lower, re.IGNORECASE)
                for match in matches:
                    if vital_type == 'blood_pressure':
                        systolic, diastolic = match.groups()
                        vitals.add(f"Blood Pressure {systolic}/{diastolic}")
                    elif vital_type == 'heart_rate':
                        hr = match.group(1)
                        vitals.add(f"Heart Rate {hr} bpm")
                    elif vital_type == 'temperature':
                        temp = match.group(1)
                        if 'c' in text_lower[match.start():match.end()]:
                            vitals.add(f"Temperature {temp}°C")
                        else:
                            vitals.add(f"Temperature {temp}°F")
                    elif vital_type == 'respiratory_rate':
                        rr = match.group(1)
                        vitals.add(f"Respiratory Rate {rr}/min")
                    elif vital_type == 'oxygen_saturation':
                        o2 = match.group(1)
                        vitals.add(f"O2 Saturation {o2}%")
                    elif vital_type == 'weight':
                        weight = match.group(1)
                        if 'kg' in text_lower[match.start():match.end()]:
                            vitals.add(f"Weight {weight} kg")
                        else:
                            vitals.add(f"Weight {weight} lbs")
                    elif vital_type == 'height':
                        if 'cm' in text_lower[match.start():match.end()]:
                            height = match.group(1)
                            vitals.add(f"Height {height} cm")
                        else:
                            feet = match.group(1)
                            inches = match.group(2)
                            vitals.add(f"Height {feet}'{inches}\"")
                    elif vital_type == 'bmi':
                        bmi = match.group(1)
                        vitals.add(f"BMI {bmi}")
        
        return vitals
    
    def normalize_vital(self, vital: str) -> Tuple[str, str]:
        vital_lower = vital.lower()
        if 'blood pressure' in vital_lower or '/' in vital:
            match = re.search(r'(\d{2,3})/(\d{2,3})', vital)
            if match:
                return ('blood_pressure', f"{match.group(1)}/{match.group(2)}")
        elif 'heart rate' in vital_lower or 'bpm' in vital_lower:
            match = re.search(r'(\d{2,3})', vital)
            if match:
                return ('heart_rate', match.group(1))
        elif 'temperature' in vital_lower or '°f' in vital_lower or '°c' in vital_lower:
            match = re.search(r'(\d{2,3}(?:\.\d{1,2})?)', vital)
            if match:
                return ('temperature', match.group(1))
        elif 'respiratory' in vital_lower or 'rr' in vital_lower:
            match = re.search(r'(\d{1,2})', vital)
            if match:
                return ('respiratory_rate', match.group(1))
        elif 'o2' in vital_lower or 'oxygen' in vital_lower or 'saturation' in vital_lower:
            match = re.search(r'(\d{2,3})', vital)
            if match:
                return ('oxygen_saturation', match.group(1))
        elif 'weight' in vital_lower:
            match = re.search(r'(\d{2,3}(?:\.\d{1,2})?)', vital)
            if match:
                return ('weight', match.group(1))
        elif 'height' in vital_lower:
            return ('height', vital)
        elif 'bmi' in vital_lower:
            match = re.search(r'(\d{2}(?:\.\d{1,2})?)', vital)
            if match:
                return ('bmi', match.group(1))
        return ('unknown', vital)
    
    def find_matches(self, reference: Set[str], candidate: Set[str]) -> Tuple[Set[str], Set[str]]:
        exact = reference.intersection(candidate)
        
        partial = set()
        for ref in reference - exact:
            ref_type, ref_value = self.normalize_vital(ref)
            
            for cand in candidate:
                cand_type, cand_value = self.normalize_vital(cand)
                
                if ref_type == cand_type and ref_value == cand_value:
                    partial.add(ref)
                    break
        
        return exact, partial

    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> Dict:
        transcript_vitals = self.extract_vitals(transcript)
        note_vitals = self.extract_vitals(note)
        
        if len(transcript_vitals) == 0:
            return {
                "detector": self.name,
                "score": 1.0,
                "explanation": "No vital signs mentioned in conversation",
                "flag": None,
                "transcript_vitals": [],
                "note_vitals": sorted(list(note_vitals)),
                "missing_vitals": [],
                "hallucinated_vitals": []
            }
        
        exact_matches, partial_matches = self.find_matches(transcript_vitals, note_vitals)
        matched = exact_matches.union(partial_matches)
        missing = transcript_vitals - matched
        
        _, note_partial = self.find_matches(note_vitals, transcript_vitals)
        note_matched = note_vitals.intersection(transcript_vitals).union(note_partial)
        hallucinated = note_vitals - note_matched
        
        recall = len(matched) / len(transcript_vitals)
        
        # Calculate precision
        if len(note_vitals) > 0:
            correct_in_note = len(note_vitals) - len(hallucinated)
            precision = correct_in_note / len(note_vitals)
        else:
            precision = 1.0 if len(transcript_vitals) == 0 else 0.0
        
        # Calculate F1 score
        if recall + precision > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        
        if len(missing) > 0:
            flag = "missing_vital"
            explanation = f"SOAP note missing {len(missing)} vital sign(s) from conversation: {sorted(list(missing))}"
        elif len(hallucinated) > 0:
            flag = "potential_hallucination"
            explanation = f"SOAP note contains {len(hallucinated)} vital sign(s) not in conversation: {sorted(list(hallucinated))}"
        else:
            flag = None
            explanation = f"All {len(transcript_vitals)} vital sign(s) from conversation captured in note"
        
        return {
            "detector": self.name,
            "score": f1_score,
            "explanation": explanation,
            "flag": flag,
            "transcript_vitals": sorted(list(transcript_vitals)),
            "note_vitals": sorted(list(note_vitals)),
            "missing_vitals": sorted(list(missing)),
            "hallucinated_vitals": sorted(list(hallucinated)),
            "recall": recall,
            "precision": precision,
            "f1_score": f1_score
        }
