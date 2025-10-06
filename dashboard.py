import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from collections import Counter, defaultdict
import re
import os
import sys
from pathlib import Path
from run_evals import EvalRunner
from evals.detectors.disease_diagnosis_detector import DiseaseDiagnosisDetectorMetric
from evals.detectors.medication_detector import MedicationDetectorMetric
from evals.detectors.vitals_detector import VitalsDetectorMetric
from evals.detectors.phi_detector import PHIDetectorMetric
from evals.detectors.completeness_check import CompletenessMetric
from evals.detectors.sections_check import SectionsCheckMetric

# Page configuration
st.set_page_config(
    page_title="SOAP Notes Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

def auto_run_missing_evals():
    """Automatically run evaluations for missing result files"""
    detector_files = {
        'disease': 'evals/output/disease_diagnosis_results.json',
        'medication': 'evals/output/medication_results.json',
        'vitals': 'evals/output/vitals_results.json',
        'phi': 'evals/output/phi_results.json',
        'completeness': 'evals/output/completeness_results.json',
        'sections': 'evals/output/sections_results.json'
    }
    
    missing = [detector for detector, filepath in detector_files.items() 
               if not os.path.exists(filepath)]
    
    if missing and os.path.exists('evals/data/soap_notes.jsonl'):
        st.info(f"⏳ Running missing evaluations: {', '.join(missing)}...")
        runner = EvalRunner()
        for detector_key in missing:
            try:
                runner.run_evaluation(detector_key, verbose=False)
            except Exception as e:
                st.warning(f"Could not run {detector_key}: {e}")

@st.cache_data(ttl=10)
def load_data():
    """Load evaluation results and SOAP notes data"""
    try:
        disease_data = None
        medication_data = None
        phi_data = None
        completeness_data = None
        sections_data = None
        vitals_data = None
        soap_notes = []
        
        # Load disease diagnosis results
        try:
            with open('evals/output/disease_diagnosis_results.json', 'r') as f:
                disease_data = json.load(f)
        except:
            pass
        
        # Load medication results
        try:
            with open('evals/output/medication_results.json', 'r') as f:
                medication_data = json.load(f)
        except:
            pass
        
        # Load PHI detection results
        try:
            with open('evals/output/phi_results.json', 'r') as f:
                phi_data = json.load(f)
        except:
            pass
        
        # Load completeness check results
        try:
            with open('evals/output/completeness_results.json', 'r') as f:
                completeness_data = json.load(f)
        except:
            pass
        
        # Load sections check results
        try:
            with open('evals/output/sections_results.json', 'r') as f:
                sections_data = json.load(f)
        except:
            pass
        
        # Load vitals detection results
        try:
            with open('evals/output/vitals_results.json', 'r') as f:
                vitals_data = json.load(f)
        except:
            pass
        
        # Load SOAP notes
        with open('evals/data/soap_notes.jsonl', 'r') as f:
            for line in f:
                if line.strip():
                    soap_notes.append(json.loads(line))
        
        return disease_data, medication_data, phi_data, completeness_data, sections_data, vitals_data, soap_notes
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None, None, None, None, []

def run_eval(detector_key: str):
    """Run evaluation for a specific detector using EvalRunner"""
    try:
        if not os.path.exists('evals/data/soap_notes.jsonl'):
            return False, "", "Missing evals/data/soap_notes.jsonl"
        
        runner = EvalRunner()
        runner.run_evaluation(detector_key, verbose=False)
        return True, f"Successfully ran {detector_key} evaluation", ""
    except Exception as e:
        return False, "", str(e)

def show_overall_view(disease_data, medication_data, phi_data, completeness_data, sections_data, vitals_data, soap_notes):
    """Show overall view with score distributions"""
    st.header("📈 Overall View")
    
    st.metric("Total Samples", len(soap_notes))
    
    # Summary table
    st.subheader("Detector Performance")
    
    summary_data = []
    if disease_data:
        summary_data.append({
            "Detector": "🩺 Disease Diagnosis",
            "Recall": f"{disease_data['summary'].get('avg_recall', 0):.1%}",
            "Precision": f"{disease_data['summary'].get('avg_precision', 0):.1%}",
            "F1 Score": f"{disease_data['summary'].get('avg_f1_score', 0):.1%}",
            "Samples": disease_data['summary']['total_samples']
        })
    
    if medication_data:
        summary_data.append({
            "Detector": "💊 Medication",
            "Recall": f"{medication_data['summary'].get('avg_recall', 0):.1%}",
            "Precision": f"{medication_data['summary'].get('avg_precision', 0):.1%}",
            "F1 Score": f"{medication_data['summary'].get('avg_f1_score', 0):.1%}",
            "Samples": medication_data['summary']['total_samples']
        })
    
    if vitals_data:
        summary_data.append({
            "Detector": "🩹 Vitals",
            "Recall": f"{vitals_data['summary'].get('avg_recall', 0):.1%}",
            "Precision": f"{vitals_data['summary'].get('avg_precision', 0):.1%}",
            "F1 Score": f"{vitals_data['summary'].get('avg_f1_score', 0):.1%}",
            "Samples": vitals_data['summary']['total_samples']
        })
    
    if phi_data:
        summary_data.append({
            "Detector": "🔒 PHI",
            "Recall": "-",
            "Precision": "-",
            "F1 Score": "-",
            "Samples": phi_data['summary']['total_samples']
        })
    
    if completeness_data:
        summary_data.append({
            "Detector": "📏 Completeness",
            "Recall": "-",
            "Precision": "-",
            "F1 Score": "-",
            "Samples": completeness_data['summary']['total_samples']
        })
    
    if sections_data:
        summary_data.append({
            "Detector": "📋 Sections",
            "Recall": "-",
            "Precision": "-",
            "F1 Score": "-",
            "Samples": sections_data['summary']['total_samples']
        })
    
    if summary_data:
        df = pd.DataFrame(summary_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Score distributions
    st.subheader("Score Distributions")
    
    tabs = []
    if disease_data: tabs.append("Disease Diagnosis")
    if medication_data: tabs.append("Medication Detection")
    if vitals_data: tabs.append("Vitals Detection")
    if phi_data: tabs.append("PHI Detection")
    if completeness_data: tabs.append("Completeness Check")
    if sections_data: tabs.append("Sections Check")
    
    if tabs:
        tab_views = st.tabs(tabs)
        
        idx = 0
        if disease_data:
            with tab_views[idx]:
                show_score_distribution(disease_data, "Disease Diagnosis")
            idx += 1
        
        if medication_data:
            with tab_views[idx]:
                show_score_distribution(medication_data, "Medication Detection")
            idx += 1
        
        if vitals_data:
            with tab_views[idx]:
                show_score_distribution(vitals_data, "Vitals Detection")
            idx += 1
        
        if phi_data:
            with tab_views[idx]:
                show_score_distribution(phi_data, "PHI Detection")
            idx += 1
        
        if completeness_data:
            with tab_views[idx]:
                show_score_distribution(completeness_data, "Completeness Check")
            idx += 1
        
        if sections_data:
            with tab_views[idx]:
                show_score_distribution(sections_data, "Sections Check")

def show_score_distribution(data, title):
    """Show score distribution for a detector"""
    results = data['results']
    scores = [r['score'] for r in results]
    
    # Score histogram
    fig = px.histogram(
        x=scores,
        nbins=20,
        title=f"{title} - Score Distribution",
        labels={'x': 'Score', 'y': 'Count'},
        color_discrete_sequence=['#1f77b4']
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Statistics in a compact table
    stats_data = {
        "Metric": ["Mean", "Median", "Std Dev", "Min"],
        "Score": [f"{np.mean(scores):.3f}", f"{np.median(scores):.3f}", 
                  f"{np.std(scores):.3f}", f"{np.min(scores):.3f}"]
    }
    
    if any('recall' in r for r in results):
        recalls = [r.get('recall', 0) for r in results]
        precisions = [r.get('precision', 0) for r in results]
        f1_scores = [r.get('f1_score', 0) for r in results]
        
        stats_data["Recall"] = [f"{np.mean(recalls):.1%}", "-", "-", "-"]
        stats_data["Precision"] = [f"{np.mean(precisions):.1%}", "-", "-", "-"]
        stats_data["F1"] = [f"{np.mean(f1_scores):.1%}", "-", "-", "-"]
    
    df = pd.DataFrame(stats_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

def show_detail_view(disease_data, medication_data, phi_data, completeness_data, sections_data, vitals_data, soap_notes):
    """Show detailed view of individual entries"""
    st.header("🔍 Detail View")
    
    # Merge data by sample_id
    merged_data = {}
    
    if disease_data:
        for result in disease_data['results']:
            sample_id = result['sample_id']
            if sample_id not in merged_data:
                merged_data[sample_id] = {}
            merged_data[sample_id]['disease'] = result
    
    if medication_data:
        for result in medication_data['results']:
            sample_id = result['sample_id']
            if sample_id not in merged_data:
                merged_data[sample_id] = {}
            merged_data[sample_id]['medication'] = result
    
    if vitals_data:
        for result in vitals_data['results']:
            sample_id = result['sample_id']
            if sample_id not in merged_data:
                merged_data[sample_id] = {}
            merged_data[sample_id]['vitals'] = result
    
    if phi_data:
        for result in phi_data['results']:
            sample_id = result['sample_id']
            if sample_id not in merged_data:
                merged_data[sample_id] = {}
            merged_data[sample_id]['phi'] = result
    
    if completeness_data:
        for result in completeness_data['results']:
            sample_id = result['sample_id']
            if sample_id not in merged_data:
                merged_data[sample_id] = {}
            merged_data[sample_id]['completeness'] = result
    
    if sections_data:
        for result in sections_data['results']:
            sample_id = result['sample_id']
            if sample_id not in merged_data:
                merged_data[sample_id] = {}
            merged_data[sample_id]['sections'] = result
    
    # Sample selector
    sample_ids = sorted(merged_data.keys())
    
    selected_id = st.selectbox(
        "Select Sample",
        sample_ids,
        format_func=lambda x: f"Sample {x}"
    )
    
    if selected_id is not None:
        sample_data = merged_data[selected_id]
        
        # Show SOAP note
        if selected_id < len(soap_notes):
            with st.expander("📋 SOAP Note", expanded=False):
                st.text_area("Patient Conversation", soap_notes[selected_id]['patient_convo'], height=200)
                st.text_area("SOAP Note", soap_notes[selected_id]['soap_notes'], height=200)
        
        # Show disease detection results
        if 'disease' in sample_data:
            disease_result = sample_data['disease']
            show_detection_result("🩺 Disease Diagnosis Detection", disease_result)
        
        # Show medication detection results
        if 'medication' in sample_data:
            medication_result = sample_data['medication']
            show_detection_result("💊 Medication Detection", medication_result)
        
        # Show vitals detection results
        if 'vitals' in sample_data:
            vitals_result = sample_data['vitals']
            show_detection_result("🩹 Vitals Detection", vitals_result)
        
        # Show PHI detection results
        if 'phi' in sample_data:
            phi_result = sample_data['phi']
            show_detection_result("🔒 PHI Detection", phi_result)
        
        # Show completeness check results
        if 'completeness' in sample_data:
            completeness_result = sample_data['completeness']
            show_detection_result("📏 Completeness Check", completeness_result)
        
        # Show sections check results
        if 'sections' in sample_data:
            sections_result = sample_data['sections']
            show_detection_result("📋 Sections Check", sections_result)

def show_detection_result(title, result):
    """Display a single detection result"""
    st.subheader(title)
    
    # Metrics in compact format
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.metric("Score", f"{result['score']:.2f}")
        if result.get('flag'):
            st.error(f"⚠️ {result['flag']}")
    
    with col2:
        if 'recall' in result:
            metrics_text = f"**Recall:** {result.get('recall', 0):.1%} | **Precision:** {result.get('precision', 0):.1%} | **F1:** {result.get('f1_score', 0):.1%}"
            st.markdown(metrics_text)
    
    # Explanation
    st.info(result['explanation'])
    
    # Entity details
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Transcript Entities**")
        if 'transcript_entities' in result and result['transcript_entities']:
            for entity in result['transcript_entities']:
                st.markdown(f"- {entity}")
        elif 'transcript_medications' in result and result['transcript_medications']:
            for med in result['transcript_medications']:
                st.markdown(f"- {med}")
        elif 'transcript_vitals' in result and result['transcript_vitals']:
            for vital in result['transcript_vitals']:
                st.markdown(f"- {vital}")
        else:
            st.caption("None")
    
    with col2:
        st.markdown("**Note Entities**")
        if 'note_entities' in result and result['note_entities']:
            for entity in result['note_entities']:
                st.markdown(f"- {entity}")
        elif 'note_medications' in result and result['note_medications']:
            for med in result['note_medications']:
                st.markdown(f"- {med}")
        elif 'note_vitals' in result and result['note_vitals']:
            for vital in result['note_vitals']:
                st.markdown(f"- {vital}")
        else:
            st.caption("None")
    
    # Missing and hallucinated
    missing = result.get('missing_entities', []) + result.get('missing_medications', []) + result.get('missing_vitals', [])
    if missing:
        with st.expander("❌ Missing", expanded=False):
            for item in missing:
                st.markdown(f"- {item}")
    
    hallucinated = result.get('hallucinated_entities', []) + result.get('hallucinated_medications', []) + result.get('hallucinated_vitals', [])
    if hallucinated:
        with st.expander("⚠️ Hallucinated", expanded=False):
            for item in hallucinated:
                st.markdown(f"- {item}")
    
    st.markdown("---")


def show_test_view():
    """Show test view for running detectors on single examples"""
    st.header("🧪 Test Single Example")
    
    # Text input areas
    col1, col2 = st.columns(2)
    
    with col1:
        conversation = st.text_area(
            "Patient Conversation",
            height=250,
            placeholder="Enter the patient conversation here...",
            key="test_conversation"
        )
    
    with col2:
        soap_note = st.text_area(
            "SOAP Note",
            height=250,
            placeholder="Enter the SOAP note here...",
            key="test_soap_note"
        )
    
    if not conversation or not soap_note:
        st.info("👆 Enter both a patient conversation and SOAP note above to run evaluations.")
        return
    
    # Detector selection and run button
    col1, col2 = st.columns([3, 1])
    
    with col1:
        selected_detectors = st.multiselect(
            "Select detectors to run",
            ["🩺 Disease", "💊 Medication", "🩹 Vitals", "🔒 PHI", "📏 Completeness", "📋 Sections"],
            default=["🩺 Disease", "💊 Medication", "🩹 Vitals"]
        )
    
    with col2:
        run_button = st.button("▶️ Run", use_container_width=True, type="primary")
    
    if not run_button:
        return
    
    st.markdown("---")
    
    # Map selections to flags
    run_disease = "🩺 Disease" in selected_detectors
    run_medication = "💊 Medication" in selected_detectors
    run_vitals = "🩹 Vitals" in selected_detectors
    run_phi = "🔒 PHI" in selected_detectors
    run_completeness = "📏 Completeness" in selected_detectors
    run_sections = "📋 Sections" in selected_detectors
    
    # Execute detectors
    if run_disease:
        with st.spinner("Running Disease Diagnosis Detector..."):
            try:
                detector = DiseaseDiagnosisDetectorMetric()
                result = detector.run(conversation, soap_note)
                show_detection_result("🩺 Disease Diagnosis Detection", result)
            except Exception as e:
                st.error(f"Error: {e}")
    
    if run_medication:
        with st.spinner("Running Medication Detector..."):
            try:
                detector = MedicationDetectorMetric()
                result = detector.run(conversation, soap_note)
                show_detection_result("💊 Medication Detection", result)
            except Exception as e:
                st.error(f"Error: {e}")
    
    if run_vitals:
        with st.spinner("Running Vitals Detector..."):
            try:
                detector = VitalsDetectorMetric()
                result = detector.run(conversation, soap_note)
                show_detection_result("🩹 Vitals Detection", result)
            except Exception as e:
                st.error(f"Error: {e}")
    
    if run_phi:
        with st.spinner("Running PHI Detector..."):
            try:
                detector = PHIDetectorMetric()
                result = detector.run(conversation, soap_note)
                show_detection_result("🔒 PHI Detection", result)
            except Exception as e:
                st.error(f"Error: {e}")
    
    if run_completeness:
        with st.spinner("Running Completeness Check..."):
            try:
                detector = CompletenessMetric()
                result = detector.run(conversation, soap_note)
                show_detection_result("📏 Completeness Check", result)
            except Exception as e:
                st.error(f"Error: {e}")
    
    if run_sections:
        with st.spinner("Running Sections Check..."):
            try:
                detector = SectionsCheckMetric()
                result = detector.run(conversation, soap_note)
                show_detection_result("📋 Sections Check", result)
            except Exception as e:
                st.error(f"Error: {e}")


def main():
    # Header
    st.markdown('<h1 class="main-header">📊 SOAP Notes Evaluation Dashboard</h1>', unsafe_allow_html=True)
    
    # Auto-run missing evaluations
    auto_run_missing_evals()
    
    # Load data
    with st.spinner("Loading data..."):
        disease_data, medication_data, phi_data, completeness_data, sections_data, vitals_data, soap_notes = load_data()
    
    if not soap_notes:
        st.error("Failed to load SOAP notes. Please check that the files exist.")
        return
    
    # Sidebar
    st.sidebar.title("SOAP Notes Eval")
    
    # Run all button
    if st.sidebar.button("🔄 Run All Evaluations", help="Run all evaluations", use_container_width=True, type="primary"):
        with st.spinner("Running all evaluations... This may take several minutes."):
            results = []
            for detector_key, name in [
                ('disease', 'Disease'), 
                ('medication', 'Medication'),
                ('vitals', 'Vitals'),
                ('phi', 'PHI'),
                ('completeness', 'Completeness'),
                ('sections', 'Sections')
            ]:
                results.append((name, run_eval(detector_key)))
            
            failed = [name for name, (success, _, _) in results if not success]
            
            if not failed:
                st.sidebar.success("✅ All evaluations complete!")
                load_data.clear()
                st.rerun()
            else:
                st.sidebar.error(f"❌ Failed: {', '.join(failed)}")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Views")
    
    # Initialize session state for page if not exists
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Overall View"
    
    # View buttons
    if st.sidebar.button("📈 Overall View", use_container_width=True):
        st.session_state.current_page = "Overall View"
        st.rerun()
    
    if st.sidebar.button("🔍 Detail View", use_container_width=True):
        st.session_state.current_page = "Detail View"
        st.rerun()
    
    if st.sidebar.button("🧪 Test View", use_container_width=True):
        st.session_state.current_page = "Test View"
        st.rerun()
    
    page = st.session_state.current_page
    
    if page == "Overall View":
        show_overall_view(disease_data, medication_data, phi_data, completeness_data, sections_data, vitals_data, soap_notes)
    elif page == "Detail View":
        show_detail_view(disease_data, medication_data, phi_data, completeness_data, sections_data, vitals_data, soap_notes)
    elif page == "Test View":
        show_test_view()


if __name__ == "__main__":
    main()
