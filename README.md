# SOAP Notes Evaluation System

Automated evaluation suite for assessing the quality and accuracy of AI-generated clinical SOAP notes against patient conversation transcripts.

## Quick Start

### Setup

1. **Activate conda environment:**
```bash
conda activate venv
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set OpenAI API key:**
```bash
export OPENAI_API_KEY="your-api-key"
```

4. **Load dataset (optional - if not already present):**
```bash
python load_dataset.py --limit 100 --output evals/data/soap_notes.jsonl
```

### Run Evaluations

**Run all evaluations:**
```bash
python run_evals.py --all
```

**Run specific detectors:**
```bash
python run_evals.py --detector vitals medication disease
```

**Custom data path:**
```bash
python run_evals.py --all --data custom_data.jsonl --output custom_output/
```

### Launch Dashboard

**Interactive visualization dashboard:**
```bash
streamlit run dashboard.py
# or
./run_dashboard.sh
```

The dashboard provides:
- Overall performance metrics across all detectors
- Detailed per-sample analysis
- Test view for evaluating single examples

## Evaluation Metrics

### 1. Disease Diagnosis Detection (`disease`)

**What it does:** Extracts diseases, diagnoses, and medical conditions from both conversation and note using LLM, then compares using LLM for accuracy.

**Key metrics:**
- Precision: % of note diagnoses that are correct (not hallucinated)
- Recall: % of conversation diagnoses captured in note
- F1 Score: Harmonic mean of precision and recall

**Flags:**
- `missing_diagnosis`: Note omits diagnoses from conversation
- `potential_hallucination`: Note includes diagnoses not mentioned in conversation

### 2. Medication Detection (`medication`)

**What it does:** Extracts medications with dosages using LLM, verifies all patient medications are documented correctly.

**Key metrics:**
- Precision: % of note medications that are correct
- Recall: % of conversation medications captured in note
- F1 Score: Overall accuracy measure

**Flags:**
- `missing_medication`: Note omits medications from conversation
- `dosage_mismatch`: Medication dosage differs between conversation and note
- `potential_hallucination`: Note includes medications not mentioned in conversation

### 3. Vitals Detection (`vitals`)

**What it does:** Uses regex patterns to extract vital signs (blood pressure, heart rate, temperature, respiratory rate, O2 saturation, weight, height, BMI).

**Key metrics:**
- Precision: % of note vitals that match conversation
- Recall: % of conversation vitals captured in note
- F1 Score: Overall vital signs accuracy

**Flags:**
- `missing_vital`: Note omits vital signs from conversation
- `potential_hallucination`: Note includes vitals not mentioned in conversation

### 4. PHI Detection (`phi`)

**What it does:** Detects Protected Health Information in notes using regex patterns (SSN, phone numbers, email addresses, street addresses, zip codes).

**Scoring:**
- Score 1.0: No PHI detected
- Score 0.5: Non-critical PHI (addresses, zip codes)
- Score 0.0: Critical PHI (SSN, phone, email)

**Flags:**
- `phi_exposure`: Any PHI detected in note

**Critical:** PHI should never appear in clinical notes for privacy/HIPAA compliance.

### 5. Completeness Check (`completeness`)

**What it does:** Verifies note length is appropriate (15-100% of transcript word count) and checks for abrupt endings/truncation.

**Scoring:**
- Score 1.0: Length appropriate, no truncation
- Score 0.7: Minor length issues
- Score 0.5: Multiple issues
- Score 0.0: Truncated or extremely short (<10% of transcript)

**Flags:**
- `incomplete_note`: Note appears truncated or too short

### 6. Sections Check (`sections`)

**What it does:** Validates presence and correct ordering of SOAP sections (Subjective, Objective, Assessment, Plan).

**Scoring:**
- Base score: 80% × (sections found / 4)
- Order bonus: +20% if sections in correct order
- Score 1.0: All sections present and correctly ordered

**Flags:**
- `missing_section`: One or more SOAP sections missing
- `wrong_order`: Sections present but out of order

## Output Format

Results are saved to `evals/output/` as JSON files:

```json
{
  "summary": {
    "total_samples": 20,
    "avg_recall": 0.95,
    "avg_precision": 0.92,
    "avg_f1_score": 0.93
  },
  "results": [
    {
      "sample_id": 0,
      "detector": "medication_detector",
      "score": 1.0,
      "explanation": "All 3 medication(s) from conversation captured in note",
      "flag": null,
      "transcript_medications": ["Metformin 500mg", "Lisinopril 10mg"],
      "note_medications": ["Metformin 500mg", "Lisinopril 10mg"],
      "missing_medications": [],
      "hallucinated_medications": [],
      "recall": 1.0,
      "precision": 1.0,
      "f1_score": 1.0
    }
  ]
}
```

## Data Format

Input data should be JSONL format with:

```json
{
  "patient_convo": "Patient conversation transcript...",
  "soap_notes": "Generated SOAP note..."
}
```

## Command Reference

**Available detectors:**
- `vitals` - Vital signs detection
- `medication` - Medication accuracy
- `disease` - Disease/diagnosis detection  
- `phi` - PHI exposure check
- `completeness` - Note completeness
- `sections` - SOAP section structure

**Run options:**
- `--all, -a` - Run all detectors
- `--detector, -d` - Specify detector(s) to run
- `--data` - Custom input data path (default: `evals/data/soap_notes.jsonl`)
- `--output` - Custom output directory (default: `evals/output`)
- `--quiet, -q` - Suppress progress messages

## Architecture

```
deepscribe/
├── run_evals.py          # Main evaluation runner
├── dashboard.py          # Streamlit visualization dashboard
├── load_dataset.py       # Dataset loader from HuggingFace
├── evals/
│   ├── detectors/        # Metric implementations
│   │   ├── base.py
│   │   ├── disease_diagnosis_detector.py  # LLM-based
│   │   ├── medication_detector.py         # LLM-based
│   │   ├── vitals_detector.py             # Regex-based
│   │   ├── phi_detector.py                # Regex-based
│   │   ├── completeness_check.py          # Rule-based
│   │   └── sections_check.py              # Rule-based
│   ├── utils/
│   │   └── llm.py        # OpenAI integration
│   ├── data/             # Input datasets
│   └── output/           # Evaluation results
└── requirements.txt
```

## Notes

- LLM-based detectors (disease, medication) require OpenAI API key
- Rule-based detectors (vitals, phi, completeness, sections) run locally
- Evaluations run asynchronously for speed
- Dashboard auto-refreshes after running evaluations

