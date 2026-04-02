import os
import time
from .loader import VideoLoader
from .detector import CursorDetector
from .processor import AnomalyProcessor

class TrackingPipeline:
    def __init__(self, model_detector='utils/detector.pt', model_lstm='model/tracker_lstm.pt'):
        self.detector = CursorDetector(model_path=model_detector)
        self.processor = AnomalyProcessor(model_path=model_lstm)

    def run_video(self, video_path, batch_size=16, progress_callback=None):
        start_time = time.time()
        loader = VideoLoader(video_path, queue_size=128)
        loader.start()
        
        cursor_data = [] # Stores [time_sec, x, y]
        processed_frames = 0
        total_frames = loader.total_frames
        
        try:
            while True:
                batch = loader.get_batch(batch_size=batch_size)
                if batch is None:
                    break
                    
                frames = [b[2] for b in batch]
                times = [b[1] for b in batch]
                
                cursors = self.detector.process_frames(frames)
                
                for t, cursor in zip(times, cursors):
                    if cursor is not None:
                        cursor_data.append([t, cursor[0], cursor[1]])
                
                processed_frames += len(batch)
                if progress_callback and total_frames > 0:
                    progress_callback(processed_frames / total_frames)
                    
        finally:
            loader.stop()

        print(f"Detection finished. total frames processed: {processed_frames}")
        print("Calculating features and anomaly scores...")
        
        mse_scores, sequence_times = self.processor.process_data(cursor_data)
        
        end_time = time.time()
        print(f"Pipeline completed in {end_time - start_time:.2f} seconds.")
        
        return mse_scores, sequence_times
