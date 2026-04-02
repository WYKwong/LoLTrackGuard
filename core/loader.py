import cv2
import queue
from multiprocessing import Process, Queue

class VideoLoader:
    def __init__(self, video_path, queue_size=128):
        self.video_path = video_path
        self.queue = Queue(maxsize=queue_size)
        self.fps = None
        self.width = None
        self.height = None
        self.total_frames = None
        self._init_metadata()

    def _init_metadata(self):
        cap = cv2.VideoCapture(self.video_path)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    def _read_frames(self):
        cap = cv2.VideoCapture(self.video_path)
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            time_sec = frame_idx / self.fps
            self.queue.put((frame_idx, time_sec, frame))
            frame_idx += 1
        cap.release()
        self.queue.put((None, None, None)) # Sentinel value for EOF

    def start(self):
        self.process = Process(target=self._read_frames)
        self.process.start()

    def get_batch(self, batch_size=8):
        batch = []
        while len(batch) < batch_size:
            try:
                frame_idx, time_sec, frame = self.queue.get(timeout=1.0)
                if frame is None: # EOF
                    if not batch:
                        return None
                    return batch
                batch.append((frame_idx, time_sec, frame))
            except queue.Empty:
                if self.process.is_alive():
                    continue
                else:
                    break
        return batch if batch else None

    def stop(self):
        if hasattr(self, 'process') and self.process.is_alive():
            self.process.terminate()
            self.process.join()

