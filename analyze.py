import argparse
import sys
from core.pipeline import TrackingPipeline

def main():
    parser = argparse.ArgumentParser(description="LoLTrackGuard Analysis CLI")
    parser.add_argument("video_path", type=str, help="Path to the gameplay video")
    
    args = parser.parse_args()
    
    pipeline = TrackingPipeline()
    mse_scores, _ = pipeline.run_video(args.video_path)
    
    if not mse_scores:
        print("Analysis failed or no cursors detected.")
        sys.exit(1)
        
    peak_score = max(mse_scores)
    print(f"Analysis Complete. Peak Anomaly Score: {peak_score:.4f}")

if __name__ == "__main__":
    main()
