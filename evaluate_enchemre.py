import json
import logging
from typing import Dict, List, Tuple
from core.agent import ChemicalRelationAgent
from config.relations import rl, CHEMICAL_RELATIONS
from collections import defaultdict

logging.basicConfig(level="INFO", format="%(asctime)s %(message)s")

class EnChemREEvaluator:
    def __init__(self):
        self.agent = ChemicalRelationAgent()
        self.predictions = []
        self.ground_truth = []
        
        # Metrics storage
        self.relation_stats = defaultdict(lambda: {
            'tp': 0,  # True Positives
            'fp': 0,  # False Positives
            'fn': 0,  # False Negatives
            'total': 0  # Total ground truth
        })
        
    def process_sample(self, sample: Dict) -> Tuple[str, str]:
        """Process a single sample and return (predicted, actual)"""
        try:
            # Get ground truth relation from labelId
            label_id = sample['labelId']
            actual_relation = rl.get_relation(label_id)
            actual_top = rl.get_top(actual_relation)
            
            # Prepare input for agent
            test_case = {
                "text": sample['text'],
                "entity1": sample['entity1'],
                "entity1_start": sample['from_offset'],
                "entity1_end": sample['from_offset'] + len(sample['entity1']),
                "entity2": sample['entity2'],
                "entity2_start": sample['to_offset'],
                "entity2_end": sample['to_offset'] + len(sample['entity2']),
            }
            
            # Run agent
            result = self.agent.process(**test_case)
            predicted_relation = result.final_relation
            
            return predicted_relation, actual_top
            
        except Exception as e:
            logging.error(f"Error processing sample {sample.get('id', 'unknown')}: {str(e)}")
            return "Unknown", "Unknown"
    
    def update_metrics(self, predicted: str, actual: str):
        """Update confusion matrix metrics"""
        if predicted == actual:
            self.relation_stats[actual]['tp'] += 1
        else:
            self.relation_stats[actual]['fn'] += 1
            self.relation_stats[predicted]['fp'] += 1
        
        self.relation_stats[actual]['total'] += 1
    
    def calculate_metrics(self) -> Dict:
        """Calculate precision, recall, F1 for each relation"""
        metrics = {}
        
        for relation, stats in self.relation_stats.items():
            if stats['tp'] + stats['fp'] > 0:
                precision = stats['tp'] / (stats['tp'] + stats['fp'])
            else:
                precision = 0.0
                
            if stats['tp'] + stats['fn'] > 0:
                recall = stats['tp'] / (stats['tp'] + stats['fn'])
            else:
                recall = 0.0
                
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
                
            metrics[relation] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': stats['total'],
                'tp': stats['tp'],
                'fp': stats['fp'],
                'fn': stats['fn']
            }
        
        return metrics
    
    def evaluate_file(self, filepath: str, output_file: str = "enchemre_results.json"):
        """Evaluate all samples in the file"""
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        results = []
        
        with open(output_file, 'w', encoding='utf-8') as out_f:
            out_f.write("EnChemRE Evaluation Results\n")
            out_f.write("="*80 + "\n\n")
            
            for idx, sample in enumerate(data):
                logging.info(f"Processing sample {idx+1}/{len(data)}")
                
                predicted, actual = self.process_sample(sample)
                
                # Update metrics
                if predicted != "Unknown" and actual != "Unknown":
                    self.update_metrics(predicted, actual)
                
                # Store result
                result = {
                    'id': sample['id'],
                    'text': sample['text'][:100] + "..." if len(sample['text']) > 100 else sample['text'],
                    'entity1': sample['entity1'],
                    'entity2': sample['entity2'],
                    'predicted': predicted,
                    'actual': actual,
                    'correct': predicted == actual,
                    'labelId': sample['labelId'],
                    'specific_relation': rl.get_relation(sample['labelId']) if 'labelId' in sample else "Unknown"
                }
                results.append(result)
                
                # Write to file
                out_f.write(f"\nSample {sample['id']}:\n")
                out_f.write(f"Text: {sample['text'][:150]}...\n")
                out_f.write(f"Entities: {sample['entity1']} → {sample['entity2']}\n")
                out_f.write(f"Predicted: {predicted}\n")
                out_f.write(f"Actual: {actual} ({result['specific_relation']})\n")
                out_f.write(f"Correct: {result['correct']}\n")
                out_f.write("-"*60 + "\n")
            
            # Calculate and write metrics
            metrics = self.calculate_metrics()
            
            out_f.write("\n\n" + "="*80 + "\n")
            out_f.write("PERFORMANCE METRICS\n")
            out_f.write("="*80 + "\n\n")
            
            # Overall metrics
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
            
            out_f.write(f"Overall (Micro-averaged):\n")
            out_f.write(f"  Precision: {micro_precision:.4f}\n")
            out_f.write(f"  Recall:    {micro_recall:.4f}\n")
            out_f.write(f"  F1-score:  {micro_f1:.4f}\n")
            out_f.write(f"  Support:   {len(data)} samples\n\n")
            
            # Per-relation metrics
            out_f.write("Per-relation metrics:\n")
            out_f.write("-"*80 + "\n")
            out_f.write(f"{'Relation':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}\n")
            out_f.write("-"*80 + "\n")
            
            for relation, metric in sorted(metrics.items()):
                out_f.write(f"{relation:<20} {metric['precision']:<12.4f} {metric['recall']:<12.4f} "
                          f"{metric['f1']:<12.4f} {metric['support']:<10}\n")
        
        # Save detailed results as JSON
        with open("detailed_results.json", 'w', encoding='utf-8') as json_f:
            json.dump({
                'results': results,
                'metrics': metrics,
                'overall': {
                    'micro_precision': micro_precision,
                    'micro_recall': micro_recall,
                    'micro_f1': micro_f1,
                    'total_samples': len(data)
                }
            }, json_f, indent=2, ensure_ascii=False)
        
        print(f"\nEvaluation complete!")
        print(f"Results saved to: {output_file}")
        print(f"Detailed results saved to: detailed_results.json")
        print(f"\nMicro-averaged F1: {micro_f1:.4f}")

def main():
    evaluator = EnChemREEvaluator()
    
    # Path to your EnChemRE dataset
    filepath = "enChemRE/output_001_10001_15000 (5000)_qiyi.json"
    
    # Optional: Process only first N samples for testing
    test_mode = True  # Set to False for full evaluation
    n_samples = 20 if test_mode else None
    
    if test_mode:
        print("Running in test mode (first 20 samples only)")
        # Load data and take first N samples
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        test_data = data[:n_samples]
        temp_file = "temp_test.json"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)
        
        evaluator.evaluate_file(temp_file, "test_results.txt")
    else:
        evaluator.evaluate_file(filepath)

if __name__ == "__main__":
    main()