from fer.fer import FER
import cv2

class EmotionDetector:
    def __init__(self, mtcnn=True):
        # mtcnn=True is slower but more accurate
        self.detector = FER(mtcnn=mtcnn)

    def detect_emotions(self, frame):
        """
        Detects faces and emotions in a frame.
        Returns a list of results. Each result contains 'box' and 'emotions'.
        """
        results = self.detector.detect_emotions(frame)
        return results

    def get_top_emotion(self, emotions):
        """
        Returns the emotion with the highest confidence.
        """
        if not emotions:
            return None, 0
        top_emotion = max(emotions, key=emotions.get)
        return top_emotion, emotions[top_emotion]
