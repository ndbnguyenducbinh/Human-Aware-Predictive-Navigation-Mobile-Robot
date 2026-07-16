#!/usr/bin/env python3
"""
Complete Evaluation Analyzer - Generate Tables 1 and 2
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
import os
import glob
from datetime import datetime

class EvaluationAnalyzer:
    def __init__(self, data_dir='~/datn/evaluation_data/'):
        self.data_dir = os.path.expanduser(data_dir)
        
        # Find latest files
        self.gt_file = self.find_latest_file('ground_truth', 'enhanced_gt_*.csv')
        self.metrics_file = self.find_latest_file('system_output', 'metrics_*.csv')
        self.predictions_file = self.find_latest_file('system_output', 'predictions_*.csv')
        self.tracking_file = self.find_latest_file('system_output', 'tracking_*.csv')
        
        # Load data
        self.load_data()
    
    def find_latest_file(self, subdir, pattern):
        """Find the most recent file matching pattern"""
        search_path = os.path.join(self.data_dir, subdir, pattern)
        files = glob.glob(search_path)
        
        if not files:
            raise FileNotFoundError(f"No files found matching {search_path}")
        
        latest_file = max(files, key=os.path.getctime)
        print(f"Found: {os.path.basename(latest_file)}")
        return latest_file
    
    def load_data(self):
        """Load all CSV files"""
        print("\n📂 Loading data files...")
        
        self.gt_df = pd.read_csv(self.gt_file)
        self.metrics_df = pd.read_csv(self.metrics_file)
        self.predictions_df = pd.read_csv(self.predictions_file)
        self.tracking_df = pd.read_csv(self.tracking_file)
        
        print(f"  Ground Truth: {len(self.gt_df)} rows")
        print(f"  Metrics: {len(self.metrics_df)} rows")
        print(f"  Predictions: {len(self.predictions_df)} rows")
        print(f"  Tracking: {len(self.tracking_df)} rows")
    
    def calculate_detection_tracking_metrics(self):
        """Calculate metrics for Table 1"""
        print("\n📊 Calculating Detection & Tracking Metrics...")
        
        # Overall MOTA
        total_gt = self.metrics_df['num_gt_visible'].sum()
        total_fp = self.metrics_df['false_positives'].sum()
        total_fn = self.metrics_df['false_negatives'].sum()
        total_idsw = self.metrics_df['id_switches'].sum()
        
        if total_gt > 0:
            mota = (1 - (total_fp + total_fn + total_idsw) / total_gt) * 100
        else:
            mota = 0
        
        # Average MOTP
        motp = self.metrics_df['motp'].mean()
        
        # Total ID switches
        id_switches = total_idsw
        
        # Average FPS
        fps = self.metrics_df['fps'].mean()
        
        # Average processing time
        avg_processing_time = self.metrics_df['processing_time_ms'].mean()
        std_processing_time = self.metrics_df['processing_time_ms'].std()
        
        return {
            'MOTA': mota,
            'MOTP': motp,
            'ID_Switches': id_switches,
            'FPS': fps,
            'Processing_Time_Mean': avg_processing_time,
            'Processing_Time_Std': std_processing_time
        }
    

    def calculate_prediction_metrics(self):
        """
        Enhanced prediction metrics calculation with automatic track-to-GT association
        and motion type correction
        """
        print("\n📊 Calculating Path Prediction Metrics with Association...")
        
        # Load data
        pred_df = self.predictions_df.copy()
        gt_df = self.gt_df.copy()
        
        # Check if we have data
        if pred_df.empty or gt_df.empty:
            print("⚠️ No prediction or ground truth data available")
            return pd.DataFrame()
        
        # ========== STEP 1: BUILD TRACK-TO-ACTOR ASSOCIATIONS ==========
        print("\n🔗 Building track-to-actor associations...")
        
        associations = self._build_track_associations(pred_df, gt_df)
        
        if not associations:
            print("❌ Could not establish any track-actor associations")
            return pd.DataFrame()
        
        print(f"✅ Established {len(associations)} associations:")
        for track_id, actor_info in associations.items():
            print(f"   Track {track_id} → Actor {actor_info['actor_id']} "
                f"({actor_info['actor_name']}), confidence: {actor_info['confidence']:.2f}")
        
        # ========== STEP 2: AUGMENT PREDICTIONS WITH GT INFO ==========
        print("\n🔄 Augmenting predictions with ground truth info...")
        
        # Add matched actor info to predictions
        pred_df['matched_actor_id'] = pred_df['track_id'].map(
            lambda x: associations.get(x, {}).get('actor_id', None)
        )
        pred_df['matched_actor_name'] = pred_df['track_id'].map(
            lambda x: associations.get(x, {}).get('actor_name', None)
        )
        pred_df['true_motion_type'] = pred_df['track_id'].map(
            lambda x: associations.get(x, {}).get('motion_type', None)
        )
        
        # Filter only matched predictions
        matched_pred_df = pred_df[pred_df['matched_actor_id'].notna()].copy()
        
        print(f"   Total predictions: {len(pred_df)}")
        print(f"   Matched predictions: {len(matched_pred_df)} "
            f"({len(matched_pred_df)/len(pred_df)*100:.1f}%)")
        
        # Motion type mapping (normalize naming)
        motion_type_map = {
            'STOPPED': 'STATIONARY',
            'STATIONARY': 'STATIONARY',
            'LINEAR': 'LINEAR',
            'CURVED': 'CURVED'
        }
        
        # Apply motion type normalization
        matched_pred_df['motion_category'] = matched_pred_df['true_motion_type'].map(
            lambda x: motion_type_map.get(x, x)
        )
        
        # ========== STEP 3: CALCULATE PREDICTION ERRORS ==========
        print("\n📏 Calculating prediction errors...")
        
        results = []
        
        # Process each motion type
        for motion_type in ['STATIONARY', 'LINEAR', 'CURVED']:
            
            # Filter predictions by TRUE motion type (from GT)
            motion_preds = matched_pred_df[
                matched_pred_df['motion_category'] == motion_type
            ].copy()
            
            if motion_preds.empty:
                print(f"   No predictions for {motion_type} motion")
                continue
            
            print(f"\n   Processing {motion_type}: {len(motion_preds)} predictions")
            
            # Process each horizon (1.0 and 2.0 seconds)
            for horizon in [1.0, 2.0]:
                
                # Filter predictions for this horizon
                horizon_preds = motion_preds[
                    np.abs(motion_preds['horizon'] - horizon) < 0.1
                ].copy()
                
                if horizon_preds.empty:
                    print(f"      No predictions for horizon {horizon}s")
                    continue
                
                errors = []
                
                # Calculate error for each prediction
                for _, pred_row in horizon_preds.iterrows():
                    
                    # Find corresponding GT row
                    gt_match = gt_df[
                        (gt_df['actor_id'] == pred_row['matched_actor_id']) &
                        (np.abs(gt_df['elapsed_time'] - pred_row['elapsed_time']) < 0.05)
                    ]
                    
                    if gt_match.empty:
                        continue
                    
                    gt_row = gt_match.iloc[0]
                    
                    # Get future GT position based on horizon
                    if horizon == 1.0:
                        future_x = gt_row['future_1s_x']
                        future_y = gt_row['future_1s_y']
                    elif horizon == 2.0:
                        future_x = gt_row['future_2s_x']
                        future_y = gt_row['future_2s_y']
                    else:
                        continue
                    
                    # Calculate prediction error
                    error = np.sqrt(
                        (pred_row['pred_x'] - future_x)**2 +
                        (pred_row['pred_y'] - future_y)**2
                    )
                    
                    errors.append(error)
                
                if errors:
                    # Calculate statistics
                    errors_array = np.array(errors)
                    
                    mae = np.mean(errors_array)
                    mae_std = np.std(errors_array)
                    
                    rmse = np.sqrt(np.mean(errors_array**2))
                    rmse_std = np.std(errors_array**2) / (2 * rmse) if rmse > 0 else 0
                    
                    # Success rate (optional, using adaptive threshold)
                    if motion_type == 'STATIONARY':
                        threshold = 0.3
                    elif horizon <= 1.0:
                        threshold = 0.5
                    else:
                        threshold = 1.0
                    
                    success_rate = (errors_array < threshold).mean() * 100
                    
                    results.append({
                        'Motion_Type': motion_type,
                        'Horizon': horizon,
                        'MAE': mae,
                        'MAE_Std': mae_std,
                        'RMSE': rmse,
                        'RMSE_Std': rmse_std,
                        'Success_Rate': success_rate,
                        'Num_Samples': len(errors)
                    })
                    
                    print(f"      Horizon {horizon}s: MAE={mae:.3f}±{mae_std:.3f}, "
                        f"RMSE={rmse:.3f}±{rmse_std:.3f}, N={len(errors)}")
        
        return pd.DataFrame(results)
    
    def _build_track_associations(self, pred_df, gt_df):
        """
        Build associations between track IDs and actor IDs using Hungarian matching
        """
        from scipy.optimize import linear_sum_assignment
        
        associations = {}
        
        # Get unique timestamps from predictions (sample first 10 for speed)
        sample_times = pred_df['elapsed_time'].unique()[:10]
        
        # Build association confidence over multiple frames
        track_actor_scores = {}  # (track_id, actor_id) -> score
        
        for timestamp in sample_times:
            # Get predictions at this time
            preds_at_t = pred_df[
                np.abs(pred_df['elapsed_time'] - timestamp) < 0.05
            ]
            
            # Get GT at this time
            gt_at_t = gt_df[
                np.abs(gt_df['elapsed_time'] - timestamp) < 0.05
            ]
            
            if preds_at_t.empty or gt_at_t.empty:
                continue
            
            # Get unique tracks and actors
            track_ids = preds_at_t['track_id'].unique()
            actor_ids = gt_at_t['actor_id'].unique()
            
            # Build cost matrix based on position
            cost_matrix = np.zeros((len(track_ids), len(actor_ids)))
            
            for i, track_id in enumerate(track_ids):
                # Get track position (use first prediction as current position estimate)
                track_pred = preds_at_t[
                    (preds_at_t['track_id'] == track_id) &
                    (preds_at_t['horizon'] == preds_at_t['horizon'].min())
                ].iloc[0]
                
                # Estimate current position (backward from prediction)
                # For horizon=1s, current ≈ pred - velocity*1s
                # Simplified: use prediction directly as rough position
                track_x = track_pred['pred_x']
                track_y = track_pred['pred_y']
                
                for j, actor_id in enumerate(actor_ids):
                    gt_row = gt_at_t[gt_at_t['actor_id'] == actor_id].iloc[0]
                    
                    # Use future position that matches the prediction horizon
                    # For association, use current position
                    gt_x = gt_row['current_x']
                    gt_y = gt_row['current_y']
                    
                    # Calculate distance
                    distance = np.sqrt((track_x - gt_x)**2 + (track_y - gt_y)**2)
                    cost_matrix[i, j] = distance
            
            # Solve assignment
            if cost_matrix.size > 0:
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                
                # Update scores
                for i, j in zip(row_ind, col_ind):
                    if cost_matrix[i, j] < 3.0:  # Max 3m distance for valid match
                        key = (track_ids[i], actor_ids[j])
                        score = 1.0 / (1.0 + cost_matrix[i, j])  # Distance to score
                        
                        if key not in track_actor_scores:
                            track_actor_scores[key] = []
                        track_actor_scores[key].append(score)
        
        # Determine final associations based on accumulated scores
        track_to_actor = {}
        
        for (track_id, actor_id), scores in track_actor_scores.items():
            avg_score = np.mean(scores)
            
            if track_id not in track_to_actor or track_to_actor[track_id][1] < avg_score:
                track_to_actor[track_id] = (actor_id, avg_score)
        
        # Build final association dictionary
        for track_id, (actor_id, confidence) in track_to_actor.items():
            # Get actor info from GT
            actor_info = gt_df[gt_df['actor_id'] == actor_id].iloc[0]
            
            associations[track_id] = {
                'actor_id': actor_id,
                'actor_name': actor_info['actor_name'],
                'motion_type': actor_info['motion_type'],
                'confidence': confidence
            }
        
        return associations
    def generate_table1(self):
        """Generate Table 1: Detection and Tracking Performance"""
        print("\n" + "="*80)
        print("TABLE 1: Detection and Tracking Performance")
        print("="*80)
        
        metrics = self.calculate_detection_tracking_metrics()
        
        # Create table data
        table_data = [[
            "YOLOv11",
            "DeepSORT",
            f"{metrics['MOTA']:.1f}",
            f"{metrics['MOTP']:.2f}",
            f"{int(metrics['ID_Switches'])}",
            f"{int(metrics['FPS'])}",
            f"{metrics['Processing_Time_Mean']:.0f} ± {metrics['Processing_Time_Std']:.0f}"
        ]]
        
        headers = [
            "Detection\nAlgorithm",
            "Tracking\nAlgorithm",
            "MOTA\n(%)",
            "MOTP\n(m)",
            "ID\nSwitches",
            "FPS",
            "Processing Time\n(ms)"
        ]
        
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # Save to file
        output_file = os.path.join(self.data_dir, 'table1_results.txt')
        with open(output_file, 'w') as f:
            f.write(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        return table_data, headers
    
    def generate_table2(self):
        """Generate Table 2: Path Prediction Accuracy"""
        print("\n" + "="*80)
        print("TABLE 2: Path Prediction Accuracy with Sensor Fusion")
        print("="*80)
        
        pred_metrics = self.calculate_prediction_metrics()
        
        if pred_metrics.empty:
            print("⚠️ No prediction metrics available")
            return None, None
        
        # Format table data
        table_data = []
        
        # Order: STATIONARY, LINEAR, CURVED
        motion_order = ['STATIONARY', 'LINEAR', 'CURVED']
        
        for motion in motion_order:
            motion_data = pred_metrics[pred_metrics['Motion_Type'] == motion]
            
            if motion_data.empty:
                # Add placeholder rows with N/A
                for horizon in [1.0, 2.0]:
                    motion_str = motion.capitalize() if horizon == 1.0 else ""
                    table_data.append([
                        motion_str,
                        f"{horizon:.1f}",
                        "N/A",
                        "N/A",
                        "N/A"
                    ])
                continue
            
            # Add rows for 1.0 and 2.0 second horizons
            for horizon in [1.0, 2.0]:
                horizon_data = motion_data[
                    np.abs(motion_data['Horizon'] - horizon) < 0.1
                ]
                
                if not horizon_data.empty:
                    row = horizon_data.iloc[0]
                    
                    # Format motion type (only show on first row)
                    if horizon == 1.0:
                        motion_str = motion.capitalize()
                    else:
                        motion_str = ""
                    
                    # Format with ± notation
                    mae_str = f"{row['MAE']:.2f} ± {row['MAE_Std']:.2f}"
                    rmse_str = f"{row['RMSE']:.2f} ± {row['RMSE_Std']:.2f}"
                    success_str = f"{row['Success_Rate']:.1f}"
                    
                    table_data.append([
                        motion_str,
                        f"{horizon:.1f}",
                        mae_str,
                        rmse_str,
                        success_str
                    ])
                else:
                    # No data for this horizon
                    motion_str = motion.capitalize() if horizon == 1.0 else ""
                    table_data.append([
                        motion_str,
                        f"{horizon:.1f}",
                        "N/A",
                        "N/A",
                        "N/A"
                    ])
        
        headers = [
            "Motion Type",
            "Horizon (s)",
            "MAE (m)",
            "RMSE (m)",
            "Success Rate (%)"
        ]
        
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # Additional statistics
        print(f"\nNote: Based on {len(pred_metrics)} motion-horizon combinations")
        if not pred_metrics.empty:
            total_samples = pred_metrics['Num_Samples'].sum()
            print(f"Total prediction samples evaluated: {total_samples}")
        
        # Save to file
        output_file = os.path.join(self.data_dir, 'table2_results.txt')
        with open(output_file, 'w') as f:
            f.write("TABLE 2: Path Prediction Accuracy with Sensor Fusion\n")
            f.write(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        return table_data, headers

    
    def plot_metrics_over_time(self):
        """Plot metrics evolution over time"""
        print("\n📈 Generating plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Convert pandas Series to numpy arrays
        elapsed_time = self.metrics_df['elapsed_time'].values
        
        # Plot 1: MOTA over time
        mota_values = self.metrics_df['mota_frame'].values * 100
        axes[0, 0].plot(elapsed_time, mota_values)
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('MOTA (%)')
        axes[0, 0].set_title('MOTA Over Time')
        axes[0, 0].grid(True)
        
        # Plot 2: MOTP over time
        motp_values = self.metrics_df['motp'].values
        axes[0, 1].plot(elapsed_time, motp_values)
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('MOTP (m)')
        axes[0, 1].set_title('MOTP Over Time')
        axes[0, 1].grid(True)
        
        # Plot 3: FPS over time
        fps_values = self.metrics_df['fps'].values
        axes[1, 0].plot(elapsed_time, fps_values)
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('FPS')
        axes[1, 0].set_title('FPS Over Time')
        axes[1, 0].grid(True)
        
        # Plot 4: ID Switches cumulative
        id_switches_cumsum = self.metrics_df['id_switches'].cumsum().values
        axes[1, 1].plot(elapsed_time, id_switches_cumsum)
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('Cumulative ID Switches')
        axes[1, 1].set_title('ID Switches Over Time')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(self.data_dir, 'metrics_plots.png')
        plt.savefig(plot_file, dpi=150)
        print(f"  Saved plot to: {plot_file}")
        
        # Don't show plot in headless environment
        try:
            plt.show()
        except:
            print("  (Display not available - plot saved to file)")
        
        plt.close()
    
    def generate_full_report(self):
        """Generate complete evaluation report"""
        print("\n" + "="*80)
        print("COMPLETE EVALUATION REPORT")
        print("="*80)
        
        # Generate tables
        table1_data, table1_headers = self.generate_table1()
        table2_data, table2_headers = self.generate_table2()
        
        # Generate plots
        self.plot_metrics_over_time()
        
        # Summary statistics
        print("\n" + "="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        
        total_time = self.metrics_df['elapsed_time'].max()
        total_frames = len(self.metrics_df)
        avg_gt = self.metrics_df['num_gt_visible'].mean()
        avg_tracks = self.metrics_df['num_tracks'].mean()
        
        print(f"  Total Experiment Time: {total_time:.1f} seconds")
        print(f"  Total Frames Processed: {total_frames}")
        print(f"  Average GT Actors Visible: {avg_gt:.1f}")
        print(f"  Average Tracks Maintained: {avg_tracks:.1f}")
        
        # Save complete report
        report_file = os.path.join(
            self.data_dir,
            f'evaluation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
        )
        
        with open(report_file, 'w') as f:
            f.write("COMPLETE EVALUATION REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("TABLE 1: Detection and Tracking Performance\n")
            f.write(tabulate(table1_data, headers=table1_headers, tablefmt="grid"))
            f.write("\n\n")
            
            if table2_data:
                f.write("TABLE 2: Path Prediction Accuracy\n")
                f.write(tabulate(table2_data, headers=table2_headers, tablefmt="grid"))
                f.write("\n\n")
            
            f.write("SUMMARY STATISTICS\n")
            f.write(f"Total Experiment Time: {total_time:.1f} seconds\n")
            f.write(f"Total Frames Processed: {total_frames}\n")
            f.write(f"Average GT Actors Visible: {avg_gt:.1f}\n")
            f.write(f"Average Tracks Maintained: {avg_tracks:.1f}\n")
        
        print(f"\n✅ Complete report saved to: {report_file}")

def main():
    """Main evaluation function"""
    print("\n" + "="*80)
    print("EVALUATION ANALYZER")
    print("="*80)
    
    try:
        analyzer = EvaluationAnalyzer()
        analyzer.generate_full_report()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please make sure you have run the experiment and generated log files.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
