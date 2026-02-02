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
        
        # NEW: Metrics storage for LABEL ID level (specific relations)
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
            
            # Get predicted_specific from the result
            predicted_top, actual_top, label_id, predicted_label, predicted_specific, sample_metrics = self.process_sample(sample)
            
            # Update metrics if not an error case
            if predicted_top != "未知关系" and actual_top != "未知关系" and label_id != -1:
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
        print(f"\n[DEBUG] Calling _generate_reports({total_samples})...")
        self._generate_reports(total_samples)
        print(f"[DEBUG] Report generation completed")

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
            
            # Extract results - CORRECTLY define all variables
            predicted_top = result.final_relation or "未知关系"
            predicted_specific = getattr(result, 'specific_relation', predicted_top)  # Get specific or fallback to top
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
                'text_preview': sample['text'][:100] + "..." if len(sample['text']) > 100 else sample['text'],
                'entity1': sample['entity1'],
                'entity2': sample['entity2'],
                'agent_results': getattr(result, 'agent_results', None)
            }
            
            print(f"[Sample {sample_id}] PROCESSING COMPLETE")
            print("="*60)
            
            # Return ALL 6 values as promised in the signature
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
        
        # Normal metric updates...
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

    def _generate_reports(self, total_samples: int):
        """Generate all output reports."""
        print(f"\n[REPORT] Starting report generation for {total_samples} samples")
        print(f"[REPORT] Mode: {self.mode}")
        print(f"[REPORT] Results count: {len(self.results)}")
        
        # 1. Save detailed results as JSON
        output_file = f"{self.mode}_detailed_results.json"
        print(f"\n[REPORT] Creating {output_file}...")
        
        try:
            # Prepare data for JSON
            report_data = {
                'mode': self.mode,
                'total_samples': total_samples,
                'results': self.results,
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
            
            print(f"[REPORT] ✓ Saved detailed results to {output_file}")
            
        except Exception as e:
            print(f"[REPORT] ✗ Failed to save {output_file}: {e}")
            import traceback
            print(f"[REPORT] Error traceback: {traceback.format_exc()}")
        
        # 2. Generate CSV for easy analysis
        print(f"\n[REPORT] Creating CSV report...")
        try:
            self._generate_csv_report()
        except Exception as e:
            print(f"[REPORT] ✗ Failed to create CSV report: {e}")

    def _generate_csv_report(self):
        """Generate CSV report for spreadsheet analysis."""
        output_file = f"{self.mode}_results.csv"
        
        try:
            import csv
            with open(output_file, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                
                # Write header
                writer.writerow([
                    'id', 'source_file', 'labelId', 'entity1', 'entity2', 
                    'predicted', 'actual', 'correct', 'confidence', 
                    'processing_time', 'text_preview'
                ])
                
                # Write data
                for result in self.results:
                    writer.writerow([
                        result.get('id', ''),
                        result.get('source_file', ''),
                        result.get('labelId', ''),
                        result.get('entity1', ''),
                        result.get('entity2', ''),
                        result.get('predicted', ''),
                        result.get('actual', ''),
                        result.get('correct_top', False),
                        result.get('confidence', 0.0),
                        result.get('processing_time', 0.0),
                        result.get('text_preview', '')[:100]
                    ])
            
            print(f"[CSV] ✓ Saved CSV report to {output_file}")
            
        except Exception as e:
            print(f"[CSV] ✗ Failed to create CSV report: {e}")    
    def update_metrics(self, predicted_top: str, actual_top: str, 
                    predicted_label: int, actual_label: int,
                    predicted_specific: str):
        """
        Update confusion matrix metrics with error awareness.
        """
        # Skip if predictions contain ERROR markers
        if (predicted_top.startswith('ERROR') or 
            predicted_specific.startswith('ERROR') or
            predicted_label == -1):
            
            print(f"[Metrics] Skipping error sample: predicted_top={predicted_top}, "
                f"predicted_label={predicted_label}")
            # Count as false negative for actual relation
            self.relation_stats[actual_top]['fn'] += 1
            self.label_stats[actual_label]['fn'] += 1
            self.relation_stats[actual_top]['total'] += 1
            self.label_stats[actual_label]['total'] += 1
            return
        
        # Normal metric updates...
        # Update TOP-LEVEL metrics
        if predicted_top == actual_top:
            self.relation_stats[actual_top]['tp'] += 1
        else:
            self.relation_stats[actual_top]['fn'] += 1
            self.relation_stats[predicted_top]['fp'] += 1
        
        self.relation_stats[actual_top]['total'] += 1
        
        # Update LABEL ID metrics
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
                
                predicted_top, actual_top, label_id, predicted_label, sample_metrics = self.process_sample(sample)
                
                # Update metrics if not an error case
                if predicted_top != "未知关系" and actual_top != "未知关系" and label_id != -1:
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
            print(f"\n[DEBUG] Calling _generate_reports({len(self.results)})...")
            self._generate_reports(len(self.results))
            print(f"[DEBUG] Report generation completed")
        
        def evaluate_directory(self, directory_path: str, max_samples_per_file: int = None, 
                            total_max_samples: int = None):
            """
            Evaluate all JSON files in a directory.
            
            Args:
                directory_path: Path to directory containing JSON files
                max_samples_per_file: Max samples per file (for testing)
                total_max_samples: Total max samples across all files
            """
            print("\n" + "="*80)
            print(f"STARTING {self.mode.upper()} DIRECTORY EVALUATION")
            print("="*80)
            print(f"Directory: {directory_path}")
            
            # Find all JSON files
            json_files = glob.glob(os.path.join(directory_path, "*.json"))
            if not json_files:
                print(f"✗ No JSON files found in {directory_path}")
                return
            
            print(f"Found {len(json_files)} JSON files:")
            for f in sorted(json_files):
                print(f"  - {os.path.basename(f)}")
            
            total_processed = 0
            
            for file_idx, filepath in enumerate(sorted(json_files), 1):
                print(f"\n{'='*80}")
                print(f"PROCESSING FILE {file_idx}/{len(json_files)}: {os.path.basename(filepath)}")
                print('='*80)
                
                try:
                    # Load data from this file
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    print(f"✓ Loaded {len(data)} samples from {os.path.basename(filepath)}")
                    
                    # Limit samples if specified
                    if max_samples_per_file:
                        data = data[:max_samples_per_file]
                        print(f"Processing first {max_samples_per_file} samples from this file")
                    
                    # Process each sample
                    for idx, sample in enumerate(data, 1):
                        if total_max_samples and total_processed >= total_max_samples:
                            print(f"\nReached total max samples limit: {total_max_samples}")
                            break
                        
                        print(f"\n[File: {os.path.basename(filepath)}] Sample {idx}/{len(data)} "
                            f"(Total processed: {total_processed+1})")
                        
                        predicted_top, actual_top, label_id, predicted_label, sample_metrics = self.process_sample(sample)
                        
                        # Update metrics if not an error case
                        if predicted_top != "未知关系" and actual_top != "未知关系" and label_id != -1:
                            self.update_metrics(predicted_top, actual_top, predicted_label, label_id, predicted_specific)
                        
                        # Store result
                        sample_metrics['source_file'] = os.path.basename(filepath)
                        self.results.append({
                            **sample_metrics,
                            'predicted': predicted_top,
                            'actual': actual_top
                        })
                        
                        total_processed += 1
                        
                        # Log progress
                        if self.timings:
                            avg_time = sum(self.timings) / len(self.timings)
                            print(f"[Progress] Average time: {avg_time:.2f}s, Total: {sum(self.timings):.1f}s")
                    
                    if total_max_samples and total_processed >= total_max_samples:
                        print(f"\nReached total max samples limit: {total_max_samples}")
                        break
                        
                except Exception as e:
                    print(f"✗ Error processing file {filepath}: {e}")
                    continue
            
            print(f"\n{'='*80}")
            print(f"DIRECTORY PROCESSING COMPLETE")
            print(f"{'='*80}")
            print(f"Total files processed: {file_idx}")
            print(f"Total samples processed: {total_processed}")
            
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
            print(f"\n[DEBUG] Calling _generate_reports({total_processed})...")
            self._generate_reports(total_processed)
            print(f"[DEBUG] Report generation completed")
        
        def _generate_reports(self, total_samples: int):
            """Generate all output reports."""
            print(f"\n[REPORT] Starting report generation for {total_samples} samples")
            print(f"[REPORT] Mode: {self.mode}")
            print(f"[REPORT] Results count: {len(self.results)}")
            print(f"[REPORT] Has top_level_metrics: {hasattr(self, 'top_level_metrics')}")
            print(f"[REPORT] Has labelid_metrics: {hasattr(self, 'labelid_metrics')}")
            
            # Debug: Check what data we have
            print(f"\n[REPORT DEBUG] Data check:")
            print(f"  Results length: {len(self.results)}")
            if hasattr(self, 'top_level_metrics'):
                print(f"  Top metrics keys: {list(self.top_level_metrics.keys())}")
            if hasattr(self, 'labelid_metrics'):
                print(f"  LabelId metrics keys: {list(self.labelid_metrics.keys())}")
            
            # 1. Save detailed results as JSON
            output_file = f"{self.mode}_detailed_results.json"
            print(f"\n[REPORT] Creating {output_file}...")
            
            try:
                # Prepare data for JSON
                report_data = {
                    'mode': self.mode,
                    'total_samples': total_samples,
                    'results': self.results,
                    'top_level_metrics': self.top_level_metrics if hasattr(self, 'top_level_metrics') else {},
                    'labelid_metrics': self.labelid_metrics if hasattr(self, 'labelid_metrics') else {},
                    'timings': {
                        'average': sum(self.timings) / len(self.timings) if self.timings else 0,
                        'total': sum(self.timings),
                        'per_sample': self.timings
                    },
                    'agent_timings': dict(self.agent_timings) if self.agent_timings else {}
                }
                
                print(f"[REPORT] JSON data prepared, size: {len(str(report_data))} chars")
                
                # Write JSON file
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(report_data, f, indent=2, ensure_ascii=False)
                
                print(f"[REPORT] ✓ Saved detailed results to {output_file}")
                
                # Verify file was created
                if os.path.exists(output_file):
                    file_size = os.path.getsize(output_file)
                    print(f"[REPORT] ✓ File verified: {output_file} ({file_size} bytes)")
                else:
                    print(f"[REPORT] ✗ File not created: {output_file}")
                    
            except Exception as e:
                print(f"[REPORT] ✗ Failed to save {output_file}: {e}")
                print(f"[REPORT] Error traceback: {traceback.format_exc()}")
                # Try minimal save
                try:
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(f"{{\"error\": \"{str(e)}\", \"mode\": \"{self.mode}\"}}")
                    print(f"[REPORT] ✓ Saved error report to {output_file}")
                except:
                    print(f"[REPORT] ✗ Could not save even error report")
            
            # 2. Generate human-readable summary
            print(f"\n[REPORT] Creating summary report...")
            try:
                self._generate_summary_report(total_samples)
            except Exception as e:
                print(f"[REPORT] ✗ Failed to create summary: {e}")
            
            # 3. Generate labelId specific report
            print(f"\n[REPORT] Creating labelId report...")
            try:
                self._generate_labelid_report(total_samples)
            except Exception as e:
                print(f"[REPORT] ✗ Failed to create labelId report: {e}")
            
            # 4. Generate CSV for easy analysis
            print(f"\n[REPORT] Creating CSV report...")
            try:
                self._generate_csv_report()
            except Exception as e:
                print(f"[REPORT] ✗ Failed to create CSV report: {e}")
            
            print(f"\n[REPORT] Report generation finished")
        
        def _generate_summary_report(self, total_samples: int):
            """Generate a human-readable summary report."""
            output_file = f"{self.mode}_summary.txt"
            print(f"[SUMMARY] Creating {output_file}...")
            
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(f"{'='*80}\n")
                    f.write(f"{self.mode.upper()} SYSTEM EVALUATION REPORT\n")
                    f.write(f"{'='*80}\n\n")
                    
                    # Overall statistics
                    f.write("OVERALL STATISTICS\n")
                    f.write(f"{'-'*80}\n")
                    f.write(f"Total samples processed: {total_samples}\n")
                    
                    successful = len([r for r in self.results if 'error' not in r])
                    f.write(f"Successfully processed: {successful}\n")
                    
                    if self.timings:
                        avg_time = sum(self.timings) / len(self.timings)
                        f.write(f"Average processing time: {avg_time:.2f} seconds\n")
                        f.write(f"Total processing time: {sum(self.timings):.2f} seconds\n")
                    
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
                    
                    f.write(f"\nOVERALL METRICS (Micro-averaged - TOP LEVEL):\n")
                    f.write(f"Precision: {micro_precision:.4f}\n")
                    f.write(f"Recall:    {micro_recall:.4f}\n")
                    f.write(f"F1-Score:  {micro_f1:.4f}\n")
                    
                    # Per-relation metrics (TOP-LEVEL) if available
                    if hasattr(self, 'top_level_metrics') and self.top_level_metrics:
                        f.write(f"\n{'='*80}\n")
                        f.write("TOP-LEVEL RELATION METRICS\n")
                        f.write(f"{'='*80}\n")
                        f.write(f"{'Relation':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}\n")
                        f.write(f"{'-'*80}\n")
                        
                        for relation, metric in sorted(self.top_level_metrics.items()):
                            f.write(f"{relation:<20} {metric['precision']:<12.4f} {metric['recall']:<12.4f} "
                                f"{metric['f1']:<12.4f} {metric['support']:<10}\n")
                    else:
                        f.write(f"\nNote: No top-level metrics available\n")
                
                print(f"[SUMMARY] ✓ Saved summary report to {output_file}")
                
            except Exception as e:
                print(f"[SUMMARY] ✗ Failed to create summary: {e}")
        
        def _generate_labelid_report(self, total_samples: int):
            """Generate report for each labelId (specific relations)."""
            output_file = f"{self.mode}_labelid_report.txt"
            print(f"[LABELID] Creating {output_file}...")
            
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(f"{'='*80}\n")
                    f.write(f"LABEL ID STATISTICS (Specific Relations)\n")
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
                        f.write(f"OVERALL LABEL ID METRICS (Micro-averaged):\n")
                        f.write(f"Precision: {label_precision:.4f}\n")
                        f.write(f"Recall:    {label_recall:.4f}\n")
                        f.write(f"F1-Score:  {label_f1:.4f}\n")
                    else:
                        f.write("No labelId metrics available.\n")
                
                print(f"[LABELID] ✓ Saved labelId report to {output_file}")
                
            except Exception as e:
                print(f"[LABELID] ✗ Failed to create labelId report: {e}")
        
        def _generate_csv_report(self):
            """Generate CSV report for spreadsheet analysis."""
            output_file = f"{self.mode}_results.csv"
            print(f"[CSV] Creating {output_file}...")
            
            try:
                with open(output_file, 'w', encoding='utf-8', newline='') as f:
                    writer = csv.writer(f)
                    
                    # Write header
                    writer.writerow([
                        'id', 'source_file', 'labelId', 'entity1', 'entity2', 
                        'predicted', 'actual', 'correct', 'confidence', 
                        'processing_time', 'text_preview'
                    ])
                    
                    # Write data
                    for result in self.results:
                        writer.writerow([
                            result.get('id', ''),
                            result.get('source_file', ''),
                            result.get('labelId', ''),
                            result.get('entity1', ''),
                            result.get('entity2', ''),
                            result.get('predicted', ''),
                            result.get('actual', ''),
                            result.get('correct_top', False),
                            result.get('confidence', 0.0),
                            result.get('processing_time', 0.0),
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
            # Evaluate all files in directory
            evaluator.evaluate_directory(
                directory_path=args.directory,
                max_samples_per_file=args.max_samples_per_file,
                total_max_samples=args.total_max_samples
            )
        else:
            # Evaluate single file
            evaluator.evaluate_file(args.file, max_samples=args.max_samples)
        
        print(f"\n" + "=" * 80)
        print("EVALUATION COMPLETE!")
        print("=" * 80)
        
        # Print quick summary
        successful = len([r for r in evaluator.results if 'error' not in r])
        if successful > 0:
            correct = len([r for r in evaluator.results if r.get('correct_top', False)])
            accuracy = correct / successful * 100
            print(f"\nQUICK SUMMARY:")
            print(f"  Processed: {successful} samples")
            print(f"  Correct: {correct}")
            print(f"  Top-level Accuracy: {accuracy:.1f}%")
        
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