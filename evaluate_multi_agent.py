#!/usr/bin/env python3
import sys
import os

# Force print immediately
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

print(f"Script: {__file__}")
print(f"Python: {sys.version}")
print(f"PID: {os.getpid()}")
print(f"Working dir: {os.getcwd()}")
print("-" * 80)

import json
import logging
import time
import csv
import argparse
import traceback
import glob
from typing import Dict, List, Tuple
from collections import defaultdict
from core.agent import ChemicalRelationAgent
from config.relations import rl

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("multi_agent_evaluation.log"),
        logging.StreamHandler()
    ]
)


class MultiAgentEvaluator:
    def __init__(self, use_multi_agent: bool = True):
        """
        Initialize the multi-agent evaluator.
        
        Args:
            use_multi_agent: Whether to use multi-agent or single agent mode
        """
        print(f"[Evaluator] Initializing with {'multi-agent' if use_multi_agent else 'single-agent'} mode")
        self.agent = ChemicalRelationAgent(use_multi_agent=use_multi_agent)
        self.mode = "multi-agent" if use_multi_agent else "single-agent"
        
        # Metrics storage for TOP-LEVEL relations
        self.relation_stats = defaultdict(lambda: {
            'tp': 0,    # True Positives
            'fp': 0,    # False Positives  
            'fn': 0,    # False Negatives
            'total': 0  # Total ground truth
        })
        
        # Metrics storage for LABEL ID level (specific relations)
        self.label_stats = defaultdict(lambda: {
            'tp': 0,    # True Positives
            'fp': 0,    # False Positives  
            'fn': 0,    # False Negatives
            'total': 0, # Total ground truth
            'relation_name': ''  # Chinese relation name
        })
        
        # Results storage
        self.results = []
        
        # Performance tracking
        self.timings = []
        self.agent_timings = defaultdict(list)
        
        print(f"[Evaluator] Initialization complete")

    def process_sample(self, sample: Dict) -> Tuple[str, str, int, int, str, Dict]:
        """Process a single sample and return results."""
        sample_id = sample.get('id', 'unknown')
        print(f"\n" + "="*60)
        print(f"[Sample {sample_id}] STARTING PROCESSING")
        print("="*60)
        
        try:
            # Start timer
            start_time = time.time()
            
            # Get ground truth - BOTH labelId and relation names
            label_id = sample['labelId']
            specific_relation = rl.get_relation(label_id)  # e.g., "反应生成"
            actual_top = rl.get_top(specific_relation)  # e.g., "反应与转化"
            print(f"[Sample {sample_id}] LabelId: {label_id}")
            print(f"[Sample {sample_id}] Specific relation: {specific_relation}")
            print(f"[Sample {sample_id}] Top-level relation: {actual_top}")
            
            # Prepare input for agent
            test_case = {
                "text": sample['text'],
                "entity1": sample['entity1'],
                "entity1_start": sample['from_offset'],
                "entity1_end": sample['from_offset'] + len(sample['entity1']),
                "entity2": sample['entity2'],
                "entity2_start": sample['to_offset'],
                "entity2_end": sample['to_offset'] + len(sample['entity2']),
                "use_multi_agent": self.agent.use_multi_agent
            }
            
            print(f"[Sample {sample_id}] Entities: '{sample['entity1']}' → '{sample['entity2']}'")
            print(f"[Sample {sample_id}] Text preview: {sample['text'][:100]}...")
            
            # Run agent
            print(f"[Sample {sample_id}] Calling agent.process()...")
            result = self.agent.process(**test_case)
            print(f"[Sample {sample_id}] Agent processing complete")
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.timings.append(processing_time)
            print(f"[Sample {sample_id}] Total processing time: {processing_time:.2f}s")
            
            # Extract results
            predicted_top = result.final_relation or "未知关系"
            predicted_specific = getattr(result, 'specific_relation', predicted_top)
            confidence = result.confidence or 0.0
            
            # Get predicted labelId if available
            predicted_label = getattr(result, 'label_id', -1)
            
            print(f"[Sample {sample_id}] PREDICTED (top): {predicted_top}")
            print(f"[Sample {sample_id}] PREDICTED (specific): {predicted_specific}")
            print(f"[Sample {sample_id}] PREDICTED (labelId): {predicted_label}")
            print(f"[Sample {sample_id}] ACTUAL (top): {actual_top}")
            print(f"[Sample {sample_id}] ACTUAL (specific): {specific_relation}")
            print(f"[Sample {sample_id}] Confidence: {confidence:.2f}")
            print(f"[Sample {sample_id}] Correct? {predicted_top == actual_top}")
            
            if hasattr(result, 'relation_candidates') and result.relation_candidates:
                print(f"[Sample {sample_id}] Candidates: {result.relation_candidates}")
            
            # Log agent-specific timings if available
            if hasattr(result, 'processing_time'):
                for agent_name, agent_time in result.processing_time.items():
                    self.agent_timings[agent_name].append(agent_time)
                    print(f"[Sample {sample_id}] {agent_name} time: {agent_time:.2f}s")
            
            # Prepare sample metrics
            sample_metrics = {
                'id': sample_id,
                'labelId': label_id,
                'processing_time': processing_time,
                'confidence': confidence,
                'predicted_top': predicted_top,
                'actual_top': actual_top,
                'predicted_specific': predicted_specific,
                'actual_specific': specific_relation,
                'predicted_labelId': predicted_label,
                'correct_top': predicted_top == actual_top,
                'correct_specific': predicted_specific == specific_relation,
                'correct_labelId': predicted_label == label_id,
                'text_preview': sample['text'][:100] + "..." if len(sample['text']) > 100 else sample['text'],
                'entity1': sample['entity1'],
                'entity2': sample['entity2'],
                'agent_results': getattr(result, 'agent_results', None)
            }
            
            print(f"[Sample {sample_id}] PROCESSING COMPLETE")
            print("="*60)
            
            return predicted_top, actual_top, label_id, predicted_label, predicted_specific, sample_metrics
            
        except Exception as e:
            print(f"[Sample {sample_id}] ✗ ERROR: {str(e)}")
            import traceback
            error_trace = traceback.format_exc()
            print(error_trace)
            logging.error(f"Error processing sample {sample_id}: {str(e)}\n{error_trace}")
            
            # Return error values
            return "ERROR", "ERROR", -1, -1, "ERROR", {
                'id': sample_id,
                'error': str(e),
                'processing_time': 0,
                'confidence': 0.0,
                'traceback': error_trace
            }
    
    def update_metrics(self, predicted_top: str, actual_top: str, 
                      predicted_label: int, actual_label: int,
                      predicted_specific: str):
        """
        Update confusion matrix metrics with error awareness.
        """
        # Skip if predictions contain ERROR markers
        if (predicted_top is None or predicted_top.startswith('ERROR') or 
            predicted_specific is None or predicted_specific.startswith('ERROR') or
            predicted_label == -1):
            
            print(f"[Metrics] Skipping error sample: predicted_top={predicted_top}, "
                f"predicted_label={predicted_label}, predicted_specific={predicted_specific}")
            
            # Count as false negative for actual relation (system failed to predict)
            if actual_top:
                self.relation_stats[actual_top]['fn'] += 1
                self.relation_stats[actual_top]['total'] += 1
            
            if actual_label != -1:
                # Initialize label stats if needed
                if actual_label not in self.label_stats:
                    relation_name = rl.get_relation(actual_label)
                    self.label_stats[actual_label]['relation_name'] = relation_name
                
                self.label_stats[actual_label]['fn'] += 1
                self.label_stats[actual_label]['total'] += 1
            
            return
        
        # Update TOP-LEVEL metrics
        if predicted_top == actual_top:
            self.relation_stats[actual_top]['tp'] += 1
        else:
            self.relation_stats[actual_top]['fn'] += 1
            self.relation_stats[predicted_top]['fp'] += 1
        
        self.relation_stats[actual_top]['total'] += 1
        
        # Update LABEL ID metrics
        # Initialize label stats if needed
        if actual_label not in self.label_stats:
            relation_name = rl.get_relation(actual_label)
            self.label_stats[actual_label]['relation_name'] = relation_name
        
        if predicted_label == actual_label:
            self.label_stats[actual_label]['tp'] += 1
        else:
            self.label_stats[actual_label]['fn'] += 1
            if predicted_label != -1:
                if predicted_label not in self.label_stats:
                    pred_relation_name = rl.get_relation(predicted_label) if predicted_label in rl.rd else "未知"
                    self.label_stats[predicted_label]['relation_name'] = pred_relation_name
                self.label_stats[predicted_label]['fp'] += 1
        
        self.label_stats[actual_label]['total'] += 1
    
    def calculate_top_level_metrics(self) -> Dict:
        """Calculate precision, recall, F1 for each TOP-LEVEL relation."""
        print("[Evaluator] Calculating top-level metrics...")
        metrics = {}
        
        for relation, stats in self.relation_stats.items():
            # Calculate precision
            if stats['tp'] + stats['fp'] > 0:
                precision = stats['tp'] / (stats['tp'] + stats['fp'])
            else:
                precision = 0.0
            
            # Calculate recall  
            if stats['tp'] + stats['fn'] > 0:
                recall = stats['tp'] / (stats['tp'] + stats['fn'])
            else:
                recall = 0.0
            
            # Calculate F1
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
            
            metrics[relation] = {
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1': round(f1, 4),
                'support': stats['total'],
                'tp': stats['tp'],
                'fp': stats['fp'],
                'fn': stats['fn']
            }
        
        print(f"[DEBUG] Calculated top-level metrics for {len(metrics)} relations")
        return metrics
    
    def calculate_labelid_metrics(self) -> Dict:
        """Calculate precision, recall, F1 for each LABEL ID (specific relation)."""
        print("[Evaluator] Calculating labelId metrics...")
        metrics = {}
        
        for label_id, stats in self.label_stats.items():
            if label_id == -1:  # Skip error cases
                continue
                
            relation_name = stats['relation_name']
            
            # Calculate precision
            if stats['tp'] + stats['fp'] > 0:
                precision = stats['tp'] / (stats['tp'] + stats['fp'])
            else:
                precision = 0.0
            
            # Calculate recall  
            if stats['tp'] + stats['fn'] > 0:
                recall = stats['tp'] / (stats['tp'] + stats['fn'])
            else:
                recall = 0.0
            
            # Calculate F1
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
            
            metrics[label_id] = {
                'relation_name': relation_name,
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1': round(f1, 4),
                'support': stats['total'],
                'tp': stats['tp'],
                'fp': stats['fp'],
                'fn': stats['fn']
            }
        
        print(f"[DEBUG] Calculated labelId metrics for {len(metrics)} labelIds")
        return metrics
    
    def evaluate_file(self, filepath: str, max_samples: int = None):
        """
        Evaluate all samples in a single file.
        
        Args:
            filepath: Path to JSON file
            max_samples: Maximum number of samples to process (for testing)
        """
        print(f"\nProcessing file: {filepath}")
        
        # Load data
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"✓ Loaded {len(data)} samples from {os.path.basename(filepath)}")
        except Exception as e:
            print(f"✗ Failed to load {filepath}: {e}")
            return
        
        # Limit samples if specified
        if max_samples:
            data = data[:max_samples]
            print(f"Processing first {max_samples} samples (for testing)")
        
        total_samples = len(data)
        print(f"Total samples to process from this file: {total_samples}")
        
        # Process each sample
        for idx, sample in enumerate(data, 1):
            print(f"\n[File: {os.path.basename(filepath)}] Progress: {idx}/{total_samples} ({idx/total_samples*100:.1f}%)")
            
            predicted_top, actual_top, label_id, predicted_label, predicted_specific, sample_metrics = self.process_sample(sample)
            
            # Update metrics if not an error case
            if predicted_top != "ERROR" and actual_top != "ERROR" and label_id != -1:
                self.update_metrics(predicted_top, actual_top, predicted_label, label_id, predicted_specific)
            
            # Store result
            sample_metrics['source_file'] = os.path.basename(filepath)
            self.results.append({
                **sample_metrics,
                'predicted': predicted_top,
                'actual': actual_top
            })
            
            # Log progress
            if self.timings:
                avg_time = sum(self.timings) / len(self.timings)
                print(f"[Progress] Average time: {avg_time:.2f}s, Total: {sum(self.timings):.1f}s")
        
        print(f"\n{'='*80}")
        print(f"FINISHED PROCESSING {len(self.results)} SAMPLES")
        print(f"{'='*80}")
        
        # Calculate final metrics
        print("\n[DEBUG] Calculating final metrics...")
        try:
            self.top_level_metrics = self.calculate_top_level_metrics()
            print(f"[DEBUG] Top-level metrics calculated: {len(self.top_level_metrics)}")
        except Exception as e:
            print(f"[DEBUG] ✗ Failed to calculate top-level metrics: {e}")
            self.top_level_metrics = {}
        
        try:
            self.labelid_metrics = self.calculate_labelid_metrics()
            print(f"[DEBUG] LabelId metrics calculated: {len(self.labelid_metrics)}")
        except Exception as e:
            print(f"[DEBUG] ✗ Failed to calculate labelId metrics: {e}")
            self.labelid_metrics = {}
        
        # Generate reports
        print(f"\n[DEBUG] Generating comprehensive reports...")
        self._generate_comprehensive_reports(total_samples)
        print(f"[DEBUG] Report generation completed")
    
    def _generate_comprehensive_reports(self, total_samples: int):
        """Generate all comprehensive output reports."""
        print(f"\n[REPORT] Starting comprehensive report generation for {total_samples} samples")
        print(f"[REPORT] Mode: {self.mode}")
        print(f"[REPORT] Results count: {len(self.results)}")
        
        # 1. Generate detailed results JSON
        self._generate_detailed_json_report(total_samples)
        
        # 2. Generate comprehensive text report (both top-level and labelId)
        self._generate_comprehensive_text_report(total_samples)
        
        # 3. Generate CSV for easy analysis
        self._generate_csv_report()
        
        print(f"\n[REPORT] All reports generated successfully")
    
    def _generate_detailed_json_report(self, total_samples: int):
        """Save detailed results as JSON."""
        output_file = f"{self.mode}_detailed_results.json"
        print(f"[JSON] Creating {output_file}...")
        
        try:
            # Prepare data for JSON
            report_data = {
                'mode': self.mode,
                'total_samples': total_samples,
                'processed_samples': len(self.results),
                'results': self.results,
                'top_level_metrics': self.top_level_metrics,
                'labelid_metrics': self.labelid_metrics,
                'timings': {
                    'average': sum(self.timings) / len(self.timings) if self.timings else 0,
                    'total': sum(self.timings),
                    'per_sample': self.timings
                },
                'agent_timings': dict(self.agent_timings) if self.agent_timings else {}
            }
            
            # Write JSON file
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            
            print(f"[JSON] ✓ Saved detailed results to {output_file}")
            
        except Exception as e:
            print(f"[JSON] ✗ Failed to save {output_file}: {e}")
    
    def _generate_comprehensive_text_report(self, total_samples: int):
        """Generate comprehensive text report with both top-level and labelId metrics."""
        output_file = f"{self.mode}_comprehensive_report.txt"
        print(f"[TEXT REPORT] Creating {output_file}...")
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                # Header
                f.write(f"{'='*80}\n")
                f.write(f"{self.mode.upper()} SYSTEM EVALUATION REPORT\n")
                f.write(f"{'='*80}\n\n")
                
                # Overall Statistics
                f.write("OVERALL STATISTICS\n")
                f.write(f"{'-'*80}\n")
                f.write(f"Total samples processed: {total_samples}\n")
                
                successful = len([r for r in self.results if 'error' not in r])
                f.write(f"Successfully processed: {successful}\n")
                
                if self.timings:
                    avg_time = sum(self.timings) / len(self.timings)
                    total_time = sum(self.timings)
                    f.write(f"Average processing time: {avg_time:.2f} seconds\n")
                    f.write(f"Total processing time: {total_time:.2f} seconds\n\n")
                
                # Overall metrics (micro-averaged) for TOP-LEVEL
                total_tp = sum(stats['tp'] for stats in self.relation_stats.values())
                total_fp = sum(stats['fp'] for stats in self.relation_stats.values())
                total_fn = sum(stats['fn'] for stats in self.relation_stats.values())
                
                if total_tp + total_fp > 0:
                    micro_precision = total_tp / (total_tp + total_fp)
                else:
                    micro_precision = 0.0
                    
                if total_tp + total_fn > 0:
                    micro_recall = total_tp / (total_tp + total_fn)
                else:
                    micro_recall = 0.0
                    
                if micro_precision + micro_recall > 0:
                    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall)
                else:
                    micro_f1 = 0.0
                
                f.write("OVERALL METRICS (Micro-averaged - TOP LEVEL):\n")
                f.write(f"Precision: {micro_precision:.4f}\n")
                f.write(f"Recall:    {micro_recall:.4f}\n")
                f.write(f"F1-Score:  {micro_f1:.4f}\n\n")
                
                # Per-relation metrics (TOP-LEVEL)
                if hasattr(self, 'top_level_metrics') and self.top_level_metrics:
                    f.write(f"{'='*80}\n")
                    f.write("TOP-LEVEL RELATION METRICS\n")
                    f.write(f"{'='*80}\n")
                    f.write(f"{'Relation':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}\n")
                    f.write(f"{'-'*80}\n")
                    
                    # Sort by F1 score descending, then by relation name
                    sorted_metrics = sorted(
                        self.top_level_metrics.items(),
                        key=lambda x: (x[1]['f1'], x[0]),
                        reverse=True
                    )
                    
                    for relation, metric in sorted_metrics:
                        f.write(f"{relation:<20} {metric['precision']:<12.4f} {metric['recall']:<12.4f} "
                              f"{metric['f1']:<12.4f} {metric['support']:<10}\n")
                
                # Label ID Statistics
                f.write(f"\n{'='*80}\n")
                f.write("LABEL ID STATISTICS (Specific Relations)\n")
                f.write(f"{'='*80}\n\n")
                f.write("Each labelId corresponds to a specific chemical relation.\n")
                f.write("This shows performance at the most granular level.\n\n")
                
                if hasattr(self, 'labelid_metrics') and self.labelid_metrics:
                    f.write(f"{'LabelID':<10} {'Relation':<25} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}\n")
                    f.write(f"{'-'*80}\n")
                    
                    # Sort by labelId
                    for label_id in sorted(self.labelid_metrics.keys()):
                        metric = self.labelid_metrics[label_id]
                        if label_id == -1:  # Skip error cases
                            continue
                            
                        relation_name = metric['relation_name']
                        f.write(f"{label_id:<10} {relation_name:<25} {metric['precision']:<12.4f} {metric['recall']:<12.4f} "
                              f"{metric['f1']:<12.4f} {metric['support']:<10}\n")
                    
                    # Calculate overall labelId metrics
                    total_label_tp = sum(metric['tp'] for metric in self.labelid_metrics.values())
                    total_label_fp = sum(metric['fp'] for metric in self.labelid_metrics.values())
                    total_label_fn = sum(metric['fn'] for metric in self.labelid_metrics.values())
                    
                    if total_label_tp + total_label_fp > 0:
                        label_precision = total_label_tp / (total_label_tp + total_label_fp)
                    else:
                        label_precision = 0.0
                        
                    if total_label_tp + total_label_fn > 0:
                        label_recall = total_label_tp / (total_label_tp + total_label_fn)
                    else:
                        label_recall = 0.0
                        
                    if label_precision + label_recall > 0:
                        label_f1 = 2 * (label_precision * label_recall) / (label_precision + label_recall)
                    else:
                        label_f1 = 0.0
                    
                    f.write(f"\n{'='*80}\n")
                    f.write("OVERALL LABEL ID METRICS (Micro-averaged):\n")
                    f.write(f"Precision: {label_precision:.4f}\n")
                    f.write(f"Recall:    {label_recall:.4f}\n")
                    f.write(f"F1-Score:  {label_f1:.4f}\n")
                
                # Performance Analysis Section
                f.write(f"\n{'='*80}\n")
                f.write("PERFORMANCE ANALYSIS\n")
                f.write(f"{'='*80}\n\n")
                
                # Top-level accuracy by category
                f.write("TOP-LEVEL ACCURACY BY CATEGORY:\n")
                f.write(f"{'-'*80}\n")
                for relation, stats in sorted(self.relation_stats.items()):
                    if stats['total'] > 0:
                        accuracy = stats['tp'] / stats['total'] if stats['total'] > 0 else 0.0
                        f.write(f"{relation:<20} {accuracy:.2%} ({stats['tp']}/{stats['total']})\n")
                
                # Most common errors
                f.write(f"\nMOST COMMON ERRORS:\n")
                f.write(f"{'-'*80}\n")
                
                # Find relations with highest false positives
                high_fp_relations = sorted(
                    [(rel, stats['fp']) for rel, stats in self.relation_stats.items() if stats['fp'] > 0],
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
                
                if high_fp_relations:
                    f.write("Top 5 relations with highest false positives:\n")
                    for rel, fp_count in high_fp_relations:
                        f.write(f"  - {rel}: {fp_count} false positives\n")
                
                # Find relations with highest false negatives
                high_fn_relations = sorted(
                    [(rel, stats['fn']) for rel, stats in self.relation_stats.items() if stats['fn'] > 0],
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
                
                if high_fn_relations:
                    f.write("\nTop 5 relations with highest false negatives:\n")
                    for rel, fn_count in high_fn_relations:
                        f.write(f"  - {rel}: {fn_count} false negatives\n")
                
                # Summary
                f.write(f"\n{'='*80}\n")
                f.write("SUMMARY\n")
                f.write(f"{'='*80}\n")
                f.write(f"Evaluation Mode: {self.mode}\n")
                f.write(f"Total Samples: {total_samples}\n")
                f.write(f"Success Rate: {successful/total_samples:.1%}\n")
                f.write(f"Top-Level Accuracy: {micro_precision:.1%}\n")
                f.write(f"Label-Level Accuracy: {label_precision:.1%}\n")
                f.write(f"Total Processing Time: {total_time/3600:.2f} hours\n")
                f.write(f"Average Time per Sample: {avg_time:.2f} seconds\n")
                
            print(f"[TEXT REPORT] ✓ Saved comprehensive report to {output_file}")
            
        except Exception as e:
            print(f"[TEXT REPORT] ✗ Failed to create comprehensive report: {e}")
    
    def _generate_csv_report(self):
        """Generate CSV report for spreadsheet analysis."""
        output_file = f"{self.mode}_results.csv"
        print(f"[CSV] Creating {output_file}...")
        
        try:
            with open(output_file, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                
                # Write header
                writer.writerow([
                    'id', 'source_file', 'labelId', 'actual_specific', 'actual_top',
                    'predicted_labelId', 'predicted_specific', 'predicted_top',
                    'correct_top', 'correct_specific', 'correct_labelId',
                    'confidence', 'processing_time', 'entity1', 'entity2', 
                    'text_preview'
                ])
                
                # Write data
                for result in self.results:
                    writer.writerow([
                        result.get('id', ''),
                        result.get('source_file', ''),
                        result.get('labelId', ''),
                        result.get('actual_specific', ''),
                        result.get('actual_top', ''),
                        result.get('predicted_labelId', ''),
                        result.get('predicted_specific', ''),
                        result.get('predicted_top', ''),
                        result.get('correct_top', False),
                        result.get('correct_specific', False),
                        result.get('correct_labelId', False),
                        result.get('confidence', 0.0),
                        result.get('processing_time', 0.0),
                        result.get('entity1', ''),
                        result.get('entity2', ''),
                        result.get('text_preview', '')[:100]
                    ])
            
            print(f"[CSV] ✓ Saved CSV report to {output_file}")
            
        except Exception as e:
            print(f"[CSV] ✗ Failed to create CSV report: {e}")


def main():
    """Main function to run evaluation."""
    print("\n" + "="*80)
    print("CHEMICAL RELATION EXTRACTION EVALUATION")
    print("="*80)
    
    try:
        parser = argparse.ArgumentParser(description='Evaluate chemical relation extraction system')
        parser.add_argument('--file', type=str, 
                           default='enChemRE/output_001_10001_15000 (5000)_qiyi.json',
                           help='Path to dataset file (for single file evaluation)')
        parser.add_argument('--directory', type=str, 
                           default='enChemRE',
                           help='Directory containing JSON files (for directory evaluation)')
        parser.add_argument('--max-samples', type=int, default=20,
                           help='Maximum number of samples to process (for single file)')
        parser.add_argument('--max-samples-per-file', type=int, default=None,
                           help='Maximum samples per file (for directory evaluation)')
        parser.add_argument('--total-max-samples', type=int, default=None,
                           help='Total maximum samples across all files')
        parser.add_argument('--mode', choices=['multi', 'single'], default='multi',
                           help='Agent mode: multi or single')
        parser.add_argument('--evaluate-all', action='store_true',
                           help='Evaluate all files in directory instead of single file')
        
        args = parser.parse_args()
        
        print(f"\nARGUMENTS:")
        print(f"  Mode: {args.mode}")
        print(f"  Evaluate all files: {args.evaluate_all}")
        
        if args.evaluate_all:
            print(f"  Directory: {args.directory}")
            if args.max_samples_per_file:
                print(f"  Max samples per file: {args.max_samples_per_file}")
            if args.total_max_samples:
                print(f"  Total max samples: {args.total_max_samples}")
        else:
            print(f"  File: {args.file}")
            print(f"  Max samples: {args.max_samples}")
        
        # Determine mode
        use_multi_agent = (args.mode == 'multi')
        
        print(f"\nCREATING EVALUATOR...")
        evaluator = MultiAgentEvaluator(use_multi_agent=use_multi_agent)
        print(f"✓ Evaluator created with {evaluator.mode} system")
        
        print(f"\nSTARTING EVALUATION...")
        
        if args.evaluate_all:
            # For directory evaluation (not implemented in this version)
            print("Directory evaluation not implemented in this version")
            print("Please use --file argument for single file evaluation")
            return 1
        else:
            # Evaluate single file
            evaluator.evaluate_file(args.file, max_samples=args.max_samples)
        
        print(f"\n" + "=" * 80)
        print("EVALUATION COMPLETE!")
        print("=" * 80)
        
        # Print quick summary
        successful = len([r for r in evaluator.results if 'error' not in r])
        if successful > 0:
            correct_top = len([r for r in evaluator.results if r.get('correct_top', False)])
            top_accuracy = correct_top / successful * 100 if successful > 0 else 0
            
            correct_specific = len([r for r in evaluator.results if r.get('correct_specific', False)])
            specific_accuracy = correct_specific / successful * 100 if successful > 0 else 0
            
            print(f"\nQUICK SUMMARY:")
            print(f"  Processed: {successful} samples")
            print(f"  Top-level Correct: {correct_top} ({top_accuracy:.1f}%)")
            print(f"  Specific Correct: {correct_specific} ({specific_accuracy:.1f}%)")
        
        # Check what files were created
        print(f"\nFILES CHECK:")
        import glob
        report_files = glob.glob(f"{evaluator.mode}_*")
        if report_files:
            for file in sorted(report_files):
                size = os.path.getsize(file) if os.path.exists(file) else 0
                print(f"  ✓ {file} ({size} bytes)")
        else:
            print(f"  ✗ No report files found!")
            
        print(f"\nEND OF EVALUATION")
            
    except Exception as e:
        print(f"\n✗ CRITICAL ERROR: {e}")
        print("\nTRACEBACK:")
        print(traceback.format_exc())
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())