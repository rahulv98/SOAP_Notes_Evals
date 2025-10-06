from typing import Dict, Optional, Set, Tuple
import re
from .base import BaseMetric
from ..utils.llm import extract_entities_with_llm

class MedicationDetectorMetric(BaseMetric):
    """
    Medication detector using LLM-based extraction.
    
    Uses GPT-4 to extract medications from clinical text, automatically filtering
    negated and hypothetical medications.
    """
    
    @property
    def name(self) -> str:
        return "medication_detector"
    
    def parse_medication(self, med_string: str) -> Tuple[str, Optional[str]]:
        """
        Parse medication string into name and dosage.
        Returns: (medication_name, dosage) or (medication_name, None)
        """
        dosage_pattern = r'\s+(\d+\.?\d*\s*(mg|mcg|g|ml|units?|iu|%|mmol)\b.*?)$'
        match = re.search(dosage_pattern, med_string, re.IGNORECASE)
        
        if match:
            dosage = match.group(1).strip()
            med_name = med_string[:match.start()].strip()
            return (med_name, dosage)
        
        return (med_string.strip(), None)
    
    def normalize_dosage(self, dosage: str) -> str:
        """Normalize dosage format for comparison."""
        if not dosage:
            return ""
        dosage = dosage.lower().replace(" ", "")
        dosage = re.sub(r'(\d)([a-z])', r'\1 \2', dosage)
        return dosage.strip()
        
    def extract_medications(self, text: str) -> Set[str]:
        system_message = "You are a medical information extraction expert. Extract medications precisely as instructed."
        
        prompt_template = """Extract all medications, drugs, or treatments mentioned in the following clinical text.
        
Rules:
- Return ONLY medications/drugs that are actively being taken or prescribed
- EXCLUDE medications that are negated (e.g., "not taking", "no allergy to")
- EXCLUDE medications that are hypothetical (e.g., "might try", "could consider")
- EXCLUDE medical devices (e.g., "CPAP machine", "nebulizer", "glucose monitor")
- Return medication name with dosage if provided (e.g., "Metformin 500mg", "Lisinopril 10mg")
- If no dosage is mentioned, return just the medication name
- Return one medication per line
- If no medications found, return nothing (completely empty, no text at all)

Text:
{text}

Medications:"""

        return extract_entities_with_llm(text, system_message, prompt_template)
    
    def find_matches(self, reference: Set[str], candidate: Set[str]) -> Tuple[Set[str], Set[str], Set[Tuple[str, str, str]]]:
        """
        Find matches between reference and candidate medications.
        Returns: (exact_matches, partial_matches, dosage_mismatches)
        dosage_mismatches: set of (med_name, ref_dosage, cand_dosage)
        """
        exact = reference.intersection(candidate)
        
        ref_parsed = {ref: self.parse_medication(ref) for ref in reference}
        cand_parsed = {cand: self.parse_medication(cand) for cand in candidate}
        
        partial = set()
        dosage_mismatches = set()
        
        for ref in reference - exact:
            ref_name, ref_dose = ref_parsed[ref]
            matched = False
            
            for cand in candidate:
                cand_name, cand_dose = cand_parsed[cand]
                
                if ref_name == cand_name:
                    if ref_dose and cand_dose:
                        if self.normalize_dosage(ref_dose) == self.normalize_dosage(cand_dose):
                            partial.add(ref)
                            matched = True
                            break
                        else:
                            dosage_mismatches.add((ref_name, ref_dose or "not specified", cand_dose or "not specified"))
                            partial.add(ref)
                            matched = True
                            break
                    else:
                        partial.add(ref)
                        matched = True
                        break
                elif ref_name in cand_name or cand_name in ref_name:
                    partial.add(ref)
                    matched = True
                    break
        
        return exact, partial, dosage_mismatches

    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> Dict:
        transcript_meds = self.extract_medications(transcript)
        note_meds = self.extract_medications(note)
        
        if len(transcript_meds) == 0:
            return {
                "detector": self.name,
                "score": 1.0,
                "explanation": "No medications mentioned in conversation",
                "flag": None,
                "transcript_medications": [],
                "note_medications": sorted(list(note_meds)),
                "missing_medications": [],
                "hallucinated_medications": [],
                "dosage_mismatches": []
            }
        
        exact_matches, partial_matches, dosage_mismatches = self.find_matches(transcript_meds, note_meds)
        matched = exact_matches.union(partial_matches)
        missing = transcript_meds - matched
        
        _, note_partial, _ = self.find_matches(note_meds, transcript_meds)
        note_matched = note_meds.intersection(transcript_meds).union(note_partial)
        hallucinated = note_meds - note_matched
        
        recall = len(matched) / len(transcript_meds)
        
        # Calculate precision
        if len(note_meds) > 0:
            correct_in_note = len(note_meds) - len(hallucinated)
            precision = correct_in_note / len(note_meds)
        else:
            precision = 1.0 if len(transcript_meds) == 0 else 0.0
        
        # Calculate F1 score
        if recall + precision > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        
        if len(missing) > 0:
            flag = "missing_medication"
            explanation = f"SOAP note missing {len(missing)} medication(s) from conversation: {sorted(list(missing))}"
        elif len(dosage_mismatches) > 0:
            flag = "dosage_mismatch"
            mismatch_details = [f"{name}: {ref_dose} (conversation) vs {cand_dose} (note)" 
                              for name, ref_dose, cand_dose in dosage_mismatches]
            explanation = f"Dosage mismatch for {len(dosage_mismatches)} medication(s): {mismatch_details}"
        elif len(hallucinated) > 0:
            flag = "potential_hallucination"
            explanation = f"SOAP note contains {len(hallucinated)} medication(s) not in conversation: {sorted(list(hallucinated))}"
        else:
            flag = None
            explanation = f"All {len(transcript_meds)} medication(s) from conversation captured in note"
        
        return {
            "detector": self.name,
            "score": f1_score,
            "explanation": explanation,
            "flag": flag,
            "transcript_medications": sorted(list(transcript_meds)),
            "note_medications": sorted(list(note_meds)),
            "missing_medications": sorted(list(missing)),
            "hallucinated_medications": sorted(list(hallucinated)),
            "dosage_mismatches": [{"medication": name, "conversation_dosage": ref_dose, "note_dosage": cand_dose} 
                                 for name, ref_dose, cand_dose in dosage_mismatches],
            "recall": recall,
            "precision": precision,
            "f1_score": f1_score
        }
