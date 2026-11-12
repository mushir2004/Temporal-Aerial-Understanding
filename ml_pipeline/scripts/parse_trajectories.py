import torch
import pandas as pd
import numpy as np
import os

def parse_dronecrowd_trajectories(annotation_path: str):
    """
    Parses DroneCrowd trajectory files to extract frame-by-frame crowd density.
    """
    if not os.path.exists(annotation_path):
        print(f"Error: Could not find dataset at {annotation_path}")
        return None

    columns = ['frame_id', 'track_id', 'x', 'y', 'width', 'height', 'conf', 'class', 'vis']
    df = pd.read_csv(annotation_path, header=None, names=columns)
    
    print(f"Total head boxes loaded: {len(df)}")
    print(f"Total unique trajectories (people): {df['track_id'].nunique()}")
    
    # Calculate density: group by frame_id and count unique track_ids
    density_curve = df.groupby('frame_id')['track_id'].nunique().reset_index()
    density_curve.rename(columns={'track_id': 'crowd_count'}, inplace=True)
    
    start_density = density_curve['crowd_count'].iloc[0]
    end_density = density_curve['crowd_count'].iloc[-1]
    peak_frame = density_curve.loc[density_curve['crowd_count'].idxmax()]
    
    density_trend = "grew" if end_density > start_density else "shrank"
    
    metrics = {
        "start_count": int(start_density),
        "end_count": int(end_density),
        "peak_count": int(peak_frame['crowd_count']),
        "peak_frame": int(peak_frame['frame_id']),
        "trend": density_trend,
        "density_curve_tensor": torch.tensor(density_curve['crowd_count'].values, dtype=torch.float32)
    }
    
    return metrics

if __name__ == "__main__":
    # Path will point to the raw DroneCrowd dataset once downloaded
    sample_path = "../../data/raw/clip_001.txt" 
    
    print("PyTorch CUDA Available:", torch.cuda.is_available())
    temporal_metrics = parse_dronecrowd_trajectories(sample_path)
    
    if temporal_metrics:
        print("\n--- PS4 Temporal Metrics ---")
        print(f"Crowd Trend: The crowd {temporal_metrics['trend']} over the clip.")
        print(f"Density Shift: {temporal_metrics['start_count']} -> {temporal_metrics['end_count']} people.")
        print(f"Peak Density: {temporal_metrics['peak_count']} people at frame {temporal_metrics['peak_frame']}.")