from collections import Counter

class Analytics:
    def __init__(self, window_size=50):
        self.window_size = window_size
        self.emotion_history = []

    def add_data(self, emotion):
        if emotion:
            self.emotion_history.append(emotion)
            if len(self.emotion_history) > self.window_size:
                self.emotion_history.pop(0)

    def calculate_stress_index(self):
        """
        Derives a simple stress indicator (0-100) based on emotion frequency.
        Negative emotions (sad, angry, fearful, disgusted) increase stress.
        """
        if not self.emotion_history:
            return 0

        stress_emotions = {'sad', 'angry', 'fear', 'disgust'}
        count = sum(1 for e in self.emotion_history if e in stress_emotions)
        
        index = (count / len(self.emotion_history)) * 100
        return round(index, 2)

    def get_emotion_distribution(self):
        return dict(Counter(self.emotion_history))
