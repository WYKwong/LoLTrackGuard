import gradio as gr
import pandas as pd
import tempfile
import os
from core.pipeline import TrackingPipeline

pipeline_instance = None

def get_pipeline():
    global pipeline_instance
    if pipeline_instance is None:
        # Load the models only when needed
        pipeline_instance = TrackingPipeline()
    return pipeline_instance

def analyze_video(video_path, progress=gr.Progress()):
    if not video_path:
        return None
        
    pipeline = get_pipeline()
    
    def my_callback(val):
        progress(val, desc="Analyzing video frames...")
        
    mse_scores, sequence_times = pipeline.run_video(video_path, progress_callback=my_callback)
    
    if not mse_scores:
        return pd.DataFrame(columns=["Time (s)", "Anomaly Score"])
        
    df = pd.DataFrame({
        "Time (s)": sequence_times,
        "Anomaly Score": mse_scores
    })
    
    return df

with gr.Blocks(title="LoLTrackGuard WebUI", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🛡️ LoLTrackGuard: Video Anomaly Detection Pipeline")
    gr.Markdown("Upload a gameplay video (.mp4) to analyze mouse movements for potential script/automation behavior.")
    
    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Gameplay Video", interactive=True)
            analyze_btn = gr.Button("Analyze Video", variant="primary")
            
        with gr.Column(scale=2):
            plot_output = gr.LinePlot(
                x="Time (s)",
                y="Anomaly Score",
                title="Anomaly Score Over Time",
                tooltip=["Time (s)", "Anomaly Score"],
                width=600,
                height=400
            )
            
    analyze_btn.click(
        fn=analyze_video,
        inputs=video_input,
        outputs=plot_output
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
