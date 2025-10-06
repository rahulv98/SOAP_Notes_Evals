from typing import Dict, Optional, Set, Tuple
from .base import BaseMetric
from ..utils.llm import extract_entities_with_llm
from difflib import SequenceMatcher

class DiseaseDiagnosisDetectorMetric(BaseMetric):
    @property
    def name(self) -> str:
        return "disease_diagnosis_detector"
        
    def extract_entities(self, text: str) -> Set[str]:
        system_message = "You are a medical information extraction expert. Extract diseases and diagnoses precisely as instructed."
        
        prompt_template = """From the text below, extract all diseases, diagnoses, and medical conditions that are mentioned or discussed in the clinical context.

Instructions:
- Include conditions that are present, being diagnosed, or considered as possible diagnoses (including "possible", "suspected", "likely", "looking at", etc.)
- Exclude only: negated conditions ("no evidence of", "denies", "ruled out"), family history ("mother has", "father had"), and past medical history explicitly marked as historical/resolved
- Extract the disease/condition names as they appear, without qualifiers like "possible" or "suspected"
- List only the disease/condition names, one per line, with no extra text or numbering
- If nothing is found, return a completely empty response (no text, no lines)

Clinical Text:
{text}

Diseases/Diagnoses:"""

        return extract_entities_with_llm(text, system_message, prompt_template)
    
    def compare_entity_sets(self, transcript_entities: Set[str], note_entities: Set[str]) -> Tuple[Set[str], Set[str]]:
        """
        Use LLM to compare two sets of medical entities and identify missing and hallucinated items.
        Returns: (missing_entities, hallucinated_entities)
        """
        from ..utils.llm import get_openai_client, retry_with_exponential_backoff
        
        if not transcript_entities:
            return set(), set()
        
        if not note_entities:
            return transcript_entities, set()
        
        client = get_openai_client()
        
        system_message = """You are an expert medical doctor and clinical documentation specialist with deep knowledge of:
- Medical terminology and disease classifications
- Symptom-to-diagnosis relationships
- Clinical documentation standards
- Medical synonyms and related conditions

Your task is to compare medical entities from a patient conversation with those documented in a clinical note."""

        user_prompt = f"""You are evaluating clinical documentation accuracy. Compare these medical entities:

**ENTITIES FROM PATIENT CONVERSATION:**
{chr(10).join(f"- {e}" for e in sorted(transcript_entities))}

**ENTITIES FROM CLINICAL NOTE:**
{chr(10).join(f"- {e}" for e in sorted(note_entities))}

**YOUR TASK:**
Determine which conversation entities are MISSING (not documented) and which note entities are HALLUCINATED (not in conversation).

**MATCHING RULES - Be LIBERAL in matching. Consider entities as MATCHED if:**

1. **Exact/Substring**: "anxiety" ↔ "anxiety disorder", "ear infections" ↔ "recurrent ear infections"
2. **Synonyms**: "depression" ↔ "major depressive disorder", "URI" ↔ "upper respiratory infection"
3. **Symptom→Diagnosis**: "heartburn" ↔ "GERD", "joint pain" ↔ "arthritis", "cough+fever" ↔ "respiratory infection"
4. **Multiple Symptoms→One Diagnosis** (IMPORTANT): 
   - ANY of: nausea, vomiting, bloating, abdominal pain, diarrhea, constipation → "gastrointestinal issues"
   - ANY of: cough, fever, chest pain, shortness of breath → "respiratory infection"
   - ANY of: joint pain, stiffness, swelling → "arthritis" or "osteoarthritis"
   - ANY of: fatigue, insomnia, feeling down, anxiety, panic → "depression" or "anxiety disorder"

**CRITICAL: If a symptom is a typical presentation of a documented diagnosis, mark it as MATCHED, not missing.**

**EXAMPLES:**
✅ MATCHED:
- "heartburn" + "GERD" in note → MATCHED
- "nausea, vomiting, bloating" + "gastrointestinal issues" in note → ALL 3 MATCHED
- "cough, fever" + "respiratory infection" in note → BOTH MATCHED
- "depression" + "major depressive disorder" in note → MATCHED
- "diabetes" + "uncontrolled diabetes" in note → MATCHED

❌ MISSING (not documented):
- "diabetes" mentioned but NO diabetes/metabolic condition in note → MISSING
- "headaches" mentioned but NO headache/migraine/neurological condition in note → MISSING

⚠️ HALLUCINATED (not in conversation):
- "hypertension" in note but patient never mentioned blood pressure/hypertension → HALLUCINATED
- "asthma" in note but patient never mentioned breathing issues/asthma → HALLUCINATED

**OUTPUT FORMAT (entity names from the original lists only):**

MISSING:
[list conversation entities not captured in note, or "None"]

HALLUCINATED:
[list note entities not mentioned in conversation, or "None"]"""

        try:
            def make_request():
                return client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0,
                    max_tokens=500
                )
            
            response = retry_with_exponential_backoff(make_request)
            
            content = response.choices[0].message.content.strip()
            
            # Parse the response
            missing = set()
            hallucinated = set()
            
            current_section = None
            for line in content.split('\n'):
                line = line.strip()
                
                if line.upper().startswith('MISSING'):
                    current_section = 'missing'
                    continue
                elif line.upper().startswith('HALLUCINATED'):
                    current_section = 'hallucinated'
                    continue
                
                if line and line.lower() != 'none' and not line.startswith('[') and not line.startswith('**'):
                    # Remove leading dash or bullet
                    entity = line.lstrip('- •*').strip()
                    
                    if not entity or entity.lower() == 'none':
                        continue
                    
                    # Match entity to original sets (case-insensitive)
                    if current_section == 'missing':
                        for t_ent in transcript_entities:
                            if entity.lower() == t_ent.lower():
                                missing.add(t_ent)
                                break
                    elif current_section == 'hallucinated':
                        for n_ent in note_entities:
                            if entity.lower() == n_ent.lower():
                                hallucinated.add(n_ent)
                                break
            
            return missing, hallucinated
            
        except Exception as e:
            # Fallback to simple exact matching if LLM fails
            exact_matches = set()
            for t in transcript_entities:
                for n in note_entities:
                    if t.lower() == n.lower() or t.lower() in n.lower() or n.lower() in t.lower():
                        exact_matches.add(t)
                        break
            
            missing = transcript_entities - exact_matches
            
            matched_notes = set()
            for n in note_entities:
                for t in transcript_entities:
                    if n.lower() == t.lower() or n.lower() in t.lower() or t.lower() in n.lower():
                        matched_notes.add(n)
                        break
            hallucinated = note_entities - matched_notes
            
            return missing, hallucinated

    def run(self, transcript: str, note: str, meta: Optional[dict] = None) -> Dict:
        transcript_entities = self.extract_entities(transcript)
        note_entities = self.extract_entities(note)
        
        if len(transcript_entities) == 0:
            return {
                "detector": self.name,
                "score": 1.0,
                "explanation": "No diseases/diagnoses mentioned in conversation",
                "flag": None,
                "transcript_entities": [],
                "note_entities": sorted(list(note_entities)),
                "missing_entities": [],
                "hallucinated_entities": []
            }
        
        # Use LLM to compare entity sets directly
        missing, hallucinated = self.compare_entity_sets(transcript_entities, note_entities)
        
        # Calculate recall: what % of conversation entities were captured
        matched_count = len(transcript_entities) - len(missing)
        recall = matched_count / len(transcript_entities) if transcript_entities else 1.0
        
        # Calculate precision: what % of note entities are correct (not hallucinated)
        if len(note_entities) > 0:
            correct_in_note = len(note_entities) - len(hallucinated)
            precision = correct_in_note / len(note_entities)
        else:
            precision = 1.0 if len(transcript_entities) == 0 else 0.0
        
        # Calculate F1 score
        if recall + precision > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        
        if len(missing) > 0:
            flag = "missing_diagnosis"
            explanation = f"SOAP note missing {len(missing)} disease(s) from conversation: {sorted(list(missing))}"
        elif len(hallucinated) > 0:
            flag = "potential_hallucination"
            explanation = f"SOAP note contains {len(hallucinated)} disease(s) not in conversation: {sorted(list(hallucinated))}"
        else:
            flag = None
            explanation = f"All {len(transcript_entities)} disease(s) from conversation captured in note"
        
        return {
            "detector": self.name,
            "score": f1_score,
            "explanation": explanation,
            "flag": flag,
            "transcript_entities": sorted(list(transcript_entities)),
            "note_entities": sorted(list(note_entities)),
            "missing_entities": sorted(list(missing)),
            "hallucinated_entities": sorted(list(hallucinated)),
            "recall": recall,
            "precision": precision,
            "f1_score": f1_score
        }
