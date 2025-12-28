import pandas as pd
import datetime
import os

class DataLogger:
    def __init__(self, log_dir="data"):
        self.log_dir = log_dir
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(self.log_dir, f"emotion_log_{timestamp}.csv")
        self.data = []

    def log(self, emotion, confidence):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = {
            "timestamp": timestamp,
            "emotion": emotion,
            "confidence": confidence
        }
        self.data.append(entry)
        
        # Incremental save to avoid data loss
        df = pd.DataFrame([entry])
        df.to_csv(self.file_path, mode='a', header=not os.path.exists(self.file_path), index=False)

    def get_history(self, limit=10):
        return self.data[-limit:]
