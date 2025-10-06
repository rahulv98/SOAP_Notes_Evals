#!/usr/bin/env python3
"""
Unified evaluation runner for all SOAP note detectors.
"""
import argparse
import sys
import json
import asyncio
from pathlib import Path
from typing import List, Dict
from load_dataset import load_soap_notes

class EvalRunner:
    """Unified evaluation runner for all detectors."""
    
    DETECTOR_CONFIGS = {
        'vitals': {
            'name': 'Vitals Detection',
            'class': 'VitalsDetectorMetric',
            'module': 'evals.detectors.vitals_detector',
            'output_file': 'vitals_results.json'
        },
        'medication': {
            'name': 'Medication Detection',
            'class': 'MedicationDetectorMetric',
            'module': 'evals.detectors.medication_detector',
            'output_file': 'medication_results.json'
        },
        'disease': {
            'name': 'Disease Diagnosis Detection',
            'class': 'DiseaseDiagnosisDetectorMetric',
            'module': 'evals.detectors.disease_diagnosis_detector',
            'output_file': 'disease_diagnosis_results.json'
        },
        'phi': {
            'name': 'PHI Detection',
            'class': 'PHIDetectorMetric',
            'module': 'evals.detectors.phi_detector',
            'output_file': 'phi_results.json'
        },
        'completeness': {
            'name': 'Completeness Check',
            'class': 'CompletenessMetric',
            'module': 'evals.detectors.completeness_check',
            'output_file': 'completeness_results.json'
        },
        'sections': {
            'name': 'Sections Check',
            'class': 'SectionsCheckMetric',
            'module': 'evals.detectors.sections_check',
            'output_file': 'sections_results.json'
        }
    }
    
    def __init__(self, data_path: str = 'evals/data/soap_notes.jsonl', 
                 output_dir: str = 'evals/output'):
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _import_detector(self, detector_key: str):
        """Dynamically import detector class."""
        config = self.DETECTOR_CONFIGS[detector_key]
        module = __import__(config['module'], fromlist=[config['class']])
        return getattr(module, config['class'])
    

    def run_evaluation(self, detector_key: str, verbose: bool = True) -> Dict:
        """Run evaluation for a specific detector"""
        if detector_key not in self.DETECTOR_CONFIGS:
            raise ValueError(f"Unknown detector: {detector_key}. Available: {list(self.DETECTOR_CONFIGS.keys())}")

        config = self.DETECTOR_CONFIGS[detector_key]

        if verbose:
            print(f"\n{'='*60}")
            print(f"Running {config['name']}")
            print(f"{'='*60}")

        detector_class = self._import_detector(detector_key)
        detector = detector_class()

        if verbose:
            print(f"Loading data from {self.data_path}...")

        items = list(load_soap_notes(self.data_path))

        results = []
        for idx, item in enumerate(items):
            transcript = item.get('patient_convo', '')
            note = item.get('soap_notes', '')
            result = detector.run(transcript, note)
            result['sample_id'] = idx
            results.append(result)
            
            if verbose and (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1} samples...")

        summary = self._compute_summary(results, detector_key)

        if verbose:
            self._print_summary(summary, detector_key)

        output_data = {
            'summary': summary,
            'results': results
        }

        output_json = self.output_dir / config['output_file']
        with open(output_json, 'w') as f:
            json.dump(output_data, f, indent=2)

        if verbose:
            print(f"\nResults saved to: {output_json}")

        return output_data
    
    def _compute_summary(self, results: List[Dict], detector_key: str) -> Dict:
        """Compute summary statistics for results."""
        summary = {
            'total_samples': len(results),
        }
        
        if detector_key in ['vitals', 'medication', 'disease']:
            if detector_key == 'vitals':
                entity_field = 'transcript_vitals'
            elif detector_key == 'medication':
                entity_field = 'transcript_medications'
            else:
                entity_field = 'transcript_entities'
            
            results_with_entities = [r for r in results if r.get('recall', 0) > 0 or len(r.get(entity_field, [])) > 0]
            summary['avg_recall'] = sum(r.get('recall', 0) for r in results_with_entities) / len(results_with_entities) if results_with_entities else 0
            summary['avg_precision'] = sum(r.get('precision', 0) for r in results_with_entities) / len(results_with_entities) if results_with_entities else 0
            summary['avg_f1_score'] = sum(r.get('f1_score', 0) for r in results_with_entities) / len(results_with_entities) if results_with_entities else 0
            
            if detector_key in ['vitals', 'medication']:
                summary[f'samples_with_{entity_field}'] = len(results_with_entities)
                summary[f'total_{entity_field}'] = sum(len(r.get(entity_field, [])) for r in results)
                
                missing_field = f'missing_{entity_field}'
                hallucinated_field = f'hallucinated_{entity_field}'
                summary[f'total_missing'] = sum(len(r.get(missing_field, [])) for r in results)
                summary[f'total_hallucinated'] = sum(len(r.get(hallucinated_field, [])) for r in results)
            elif detector_key == 'disease':
                summary['samples_with_entities'] = len(results_with_entities)
                summary['total_transcript_entities'] = sum(len(r.get('transcript_entities', [])) for r in results)
                summary['total_missing'] = sum(len(r.get('missing_entities', [])) for r in results)
                summary['total_hallucinated'] = sum(len(r.get('hallucinated_entities', [])) for r in results)
        
        if detector_key in ['phi', 'completeness', 'sections']:
            summary['avg_score'] = sum(r['score'] for r in results) / len(results) if results else 0
        
        if detector_key == 'phi':
            summary['total_phi'] = sum(r.get('total_phi_count', 0) for r in results)
        
        if detector_key == 'completeness':
            summary['avg_ratio'] = sum(r.get('word_count_ratio', 0) for r in results) / len(results) if results else 0
        
        if detector_key == 'sections':
            summary['all_sections_present'] = sum(1 for r in results if len(r.get('missing', [])) == 0)
            summary['correct_order'] = sum(1 for r in results if r.get('in_order', False))
        
        return summary
    
    def _print_summary(self, summary: Dict, detector_key: str):
        """Print summary statistics."""
        print(f"\nResults Summary:")
        print(f"Total samples: {summary['total_samples']}")
        
        if 'avg_recall' in summary:
            print(f"Average recall: {summary['avg_recall']:.3f}")
        if 'avg_precision' in summary:
            print(f"Average precision: {summary['avg_precision']:.3f}")
        if 'avg_f1_score' in summary:
            print(f"Average F1 score: {summary['avg_f1_score']:.3f}")
        if 'avg_score' in summary:
            print(f"Average score: {summary['avg_score']:.3f}")
        if 'avg_ratio' in summary:
            print(f"Average word count ratio: {summary['avg_ratio']:.2%}")
    
    def run_all(self, verbose: bool = True) -> Dict[str, Dict]:
        """Run all evaluations."""
        all_results = {}
        for detector_key in self.DETECTOR_CONFIGS.keys():
            try:
                result = self.run_evaluation(detector_key, verbose=verbose)
                all_results[detector_key] = result
            except Exception as e:
                print(f"\nError running {detector_key}: {e}")
                all_results[detector_key] = {'error': str(e)}
        return all_results

def main():
    parser = argparse.ArgumentParser(
        description='Run evaluations on SOAP notes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all evaluations
  python run_evals.py --all
  
  # Run specific detector
  python run_evals.py --detector vitals
  
  # Run multiple detectors
  python run_evals.py --detector vitals medication disease
  
  # Use custom data path
  python run_evals.py --all --data custom_data.jsonl --output custom_output/

Available detectors: vitals, medication, disease, phi, completeness, sections
        """
    )
    
    parser.add_argument(
        '--detector', '-d',
        nargs='+',
        choices=['vitals', 'medication', 'disease', 'phi', 'completeness', 'sections'],
        help='Specific detector(s) to run'
    )
    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help='Run all detectors'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='evals/data/soap_notes.jsonl',
        help='Path to input JSONL data file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='evals/output',
        help='Path to output directory'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress progress messages'
    )
    
    args = parser.parse_args()
    
    if not args.all and not args.detector:
        parser.print_help()
        print("\nError: Please specify --all or --detector")
        sys.exit(1)
    
    runner = EvalRunner(data_path=args.data, output_dir=args.output)
    verbose = not args.quiet
    
    try:
        if args.all:
            print("Running all evaluations...")
            results = runner.run_all(verbose=verbose)
            
            print("\n" + "="*60)
            print("FINAL SUMMARY")
            print("="*60)
            for detector_key, result in results.items():
                if 'error' in result:
                    print(f"\n{detector_key}: ERROR - {result['error']}")
                else:
                    summary = result['summary']
                    print(f"\n{detector_key}:")
                    print(f"  Total samples: {summary['total_samples']}")
                    if 'avg_recall' in summary:
                        print(f"  Recall: {summary['avg_recall']:.3f}")
                    if 'avg_precision' in summary:
                        print(f"  Precision: {summary['avg_precision']:.3f}")
                    if 'avg_f1_score' in summary:
                        print(f"  F1 Score: {summary['avg_f1_score']:.3f}")
                    if 'avg_score' in summary:
                        print(f"  Score: {summary['avg_score']:.3f}")
        else:
            for detector_key in args.detector:
                runner.run_evaluation(detector_key, verbose=verbose)
        
        print("\n✅ Evaluation complete!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()

