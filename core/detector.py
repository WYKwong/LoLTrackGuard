from ultralytics import YOLO

class CursorDetector:
    def __init__(self, model_path='utils/detector.pt'):
        self.model = YOLO(model_path)

    def process_frames(self, frames):
        # frames is a list of numpy RGB/BGR arrays
        results = self.model(frames, verbose=False)
        batch_cursors = []
        for result in results:
            best_cursor = None
            highest_conf = 0.5
            if len(result.boxes) > 0:
                for cursor in result.boxes:
                    conf = cursor.conf.item()
                    if conf > highest_conf:
                        highest_conf = conf
                        xyxy = cursor.xyxy.cpu().numpy()[0]
                        x1, y1 = xyxy[0], xyxy[1]
                        best_cursor = (x1, y1)
            batch_cursors.append(best_cursor)
        return batch_cursors
