import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import tensorflow as tf
import json
import time
import os

class VietnameseTelex:
    """Vietnamese Telex input method"""
    def __init__(self):
        self.vowel_map = {
            'aw': 'ă', 'aa': 'â', 'ee': 'ê', 'oo': 'ô', 'ow': 'ơ', 'uw': 'ư', 'dd': 'đ',
            'as': 'á', 'af': 'à', 'ar': 'ả', 'ax': 'ã', 'aj': 'ạ',
            'es': 'é', 'ef': 'è', 'er': 'ẻ', 'ex': 'ẽ', 'ej': 'ẹ',
            'is': 'í', 'if': 'ì', 'ir': 'ỉ', 'ix': 'ĩ', 'ij': 'ị',
            'os': 'ó', 'of': 'ò', 'or': 'ỏ', 'ox': 'õ', 'oj': 'ọ',
            'us': 'ú', 'uf': 'ù', 'ur': 'ủ', 'ux': 'ũ', 'uj': 'ụ',
            'ys': 'ý', 'yf': 'ỳ', 'yr': 'ỷ', 'yx': 'ỹ', 'yj': 'ỵ',
        }
        self.patterns = sorted(self.vowel_map.keys(), key=len, reverse=True)

    def convert(self, text):
        result = text.lower()
        for pattern in self.patterns:
            result = result.replace(pattern, self.vowel_map[pattern])
        return result

class ASLFingerspellingDetector:
    def __init__(self, model_path='model.tflite', inference_args_path='inference_args.json'):
        print("ASL Fingerspelling Recognition - FIXED LOGIC")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(inference_args_path):
            raise FileNotFoundError(f"Inference args not found: {inference_args_path}")

        print(f"\n[INIT] Model: {model_path}")
        print("\n[1/5] Loading TFLite model...")
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        try:
            self.prediction_fn = self.interpreter.get_signature_runner("serving_default")
            print(" -> OK")
        except:
            raise Exception("Model must have 'serving_default' signature")

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        print("[2/5] Loading inference arguments...")
        with open(inference_args_path, 'r') as f:
            self.inference_args = json.load(f)
        self.selected_columns = self.inference_args.get('selected_columns', [])
        print(f" -> {len(self.selected_columns)} columns")

        print("[3/5] Loading character mapping...")
        char_map_path = os.path.join(os.path.dirname(model_path), 'character_to_prediction_index.json')
        with open(char_map_path, 'r') as f:
            char_map = json.load(f)
        self.rev_character_map = {i: c for c, i in char_map.items() if i < 59}
        print(f" -> {len(self.rev_character_map)} chars")

        print("[4/5] Initializing MediaPipe...")
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.1,
            min_tracking_confidence=0.1
        )
        self.mp_drawing = mp.solutions.drawing_utils
        print(" -> OK")

        print("[5/5] Setting up detection...")
        self.BUFFER_SIZE = 10
        self.frame_buffer = deque(maxlen=self.BUFFER_SIZE)
        self.buffer_locked = False

        # State
        self.letter_predicted = False
        self.sentence = ""
        self.current_word = ""
        self.current_letter = ""     
        self.last_predicted_letter = ""

        # Timing
        self.last_detection_time = 0
        self.DETECTION_INTERVAL = 0.5
        self.hand_present_time = None
        self.no_hand_time = None
        self.MIN_HOLD_TIME = 1.5
        self.NO_HAND_THRESHOLD = 1.5

        # Hand state counters
        self.hand_detected = False
        self.hand_count = 0
        self.no_hand_count = 0

        # Confidence
        self.letter_confidence = 0.0
        self.detected_text = ""
        self.telex = VietnameseTelex()

        self.last_detection_failed = False
        self.last_error_message = ""

        self.MIN_CONFIDENCE = 0.60     # minimum average confidence to accept a detection
        self.MAX_UNCERTAINTY = 0.4     # maximum normalized entropy

        print(" -> Ready\n")

    def extract_parquet_row(self, frame):
        """Extract landmarks in parquet format"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        has_hand = (results.left_hand_landmarks is not None or results.right_hand_landmarks is not None)
        if not has_hand:
            return None, False, results

        row = np.zeros(1629, dtype=np.float32)

        def get_landmark_value(landmarks, idx, coord):
            if landmarks is None or idx >= len(landmarks.landmark):
                return np.nan
            lm = landmarks.landmark[idx]
            if coord == 'x':
                return lm.x
            elif coord == 'y':
                return lm.y
            elif coord == 'z':
                return lm.z
            return np.nan

        for i, col_name in enumerate(self.selected_columns):
            parts = col_name.split('_')
            coord = parts[0]
            if len(parts) == 3:
                landmark_type = parts[1]
                idx = int(parts[2])
            elif len(parts) == 4:
                landmark_type = parts[1] + '_' + parts[2]
                idx = int(parts[3])
            else:
                continue

            if landmark_type == 'face':
                landmarks = results.face_landmarks
            elif landmark_type == 'pose':
                landmarks = results.pose_landmarks
            elif landmark_type.endswith('hand'):
                if 'left' in landmark_type:
                    landmarks = results.left_hand_landmarks
                else:
                    landmarks = results.right_hand_landmarks
            else:
                landmarks = None

            row[i] = get_landmark_value(landmarks, idx, coord)

        return row, True, results

    def predict_from_buffer(self):
        """Predict from buffer"""
        if len(self.frame_buffer) < self.BUFFER_SIZE:
            return '', 0.0, 1.0
        try:
            inputs = np.stack(list(self.frame_buffer), axis=0).astype(np.float32)
            output = self.prediction_fn(inputs=inputs)
            predictions = output['outputs']
            if predictions.size == 0:
                return '', 0.0, 1.0

            pred_indices = np.argmax(predictions, axis=1)
            phrase = ''.join([self.rev_character_map.get(int(idx), '') for idx in pred_indices])
            phrase = phrase.strip().upper()  # LUÔN LUÔN IN HOA

            confidences = np.max(predictions, axis=1)
            avg_confidence = np.mean(confidences)

            eps = 1e-10
            entropy = -np.sum(predictions * np.log(predictions + eps), axis=1)
            avg_entropy = np.mean(entropy)
            max_entropy = np.log(59)
            normalized_entropy = avg_entropy / max_entropy

            cleaned_phrase = self.clean_phrase(phrase)
            return cleaned_phrase, float(avg_confidence), float(normalized_entropy)
        except Exception as e:
            print(f"[ERROR] Prediction: {e}")
            return '', 0.0, 1.0

    def clean_phrase(self, phrase):
        """Clean phrase"""
        if not phrase:
            return ''
        phrase = phrase.upper()
        cleaned = []
        prev_char = None
        for char in phrase:
            if char != prev_char:
                cleaned.append(char)
            prev_char = char
        phrase = ''.join(cleaned)
        if phrase:
            letter_count = sum(1 for c in phrase if c.isalpha())
            if letter_count / len(phrase) < 0.5:
                phrase = ''.join([c for c in phrase if c.isalpha()])
        return phrase

    def update_hand_state(self, hand_detected):
        """Update hand state"""
        current_time = time.time()
        if hand_detected:
            self.hand_count += 1
            self.no_hand_count = 0
            if self.hand_count >= 2 and not self.hand_detected:
                self.hand_detected = True
                self.hand_present_time = current_time
                self.no_hand_time = None
                print("\n[OK] Hand detected!")
        else:
            self.no_hand_count += 1
            self.hand_count = 0
            if self.no_hand_count >= 2 and self.hand_detected:
                if self.no_hand_time is None:
                    self.no_hand_time = current_time
                if current_time - self.no_hand_time >= self.NO_HAND_THRESHOLD:
                    self.hand_detected = False
                    self.frame_buffer.clear()
                    self.buffer_locked = False
                    print("[X] Hand lost")

    def process_frame(self, frame):
        """Process frame"""
        current_time = time.time()
        row, hand_detected, mp_results = self.extract_parquet_row(frame)
        self.update_hand_state(hand_detected)

        # Reset last failure flag each new frame
        self.last_detection_failed = False
        self.last_error_message = ""

        if self.hand_detected and row is not None:
            # fill buffer until full
            if not self.buffer_locked and len(self.frame_buffer) < self.BUFFER_SIZE:
                self.frame_buffer.append(row)

            if len(self.frame_buffer) == self.BUFFER_SIZE and not self.buffer_locked:
                self.buffer_locked = True
                print(f"[BUFFER LOCKED] Size: {len(self.frame_buffer)}")

            # When buffer full and locked, run prediction ONCE (set letter_predicted to prevent repeat)
            if (len(self.frame_buffer) == self.BUFFER_SIZE and self.buffer_locked and not self.letter_predicted):
                phrase, confidence, uncertainty = self.predict_from_buffer()

                # Check thresholds: require both low uncertainty and high confidence
                if phrase and len(phrase) > 0 and (uncertainty < self.MAX_UNCERTAINTY) and (confidence >= self.MIN_CONFIDENCE):
                    # ACCEPT detection — but DO NOT commit to current_word yet.
                    # Only show current_letter and pause for selection.
                    letter = phrase[0].upper() if phrase else ''
                    self.current_letter = letter
                    # DO NOT append to current_word here (fix duplication bug).
                    self.last_predicted_letter = letter
                    self.letter_confidence = confidence
                    self.letter_predicted = True
                    self.last_detection_time = current_time
                    print(f"[LETTER SUGGESTED] '{letter}' ({confidence:.0%}) | Waiting for selection")
                else:
                    # REJECT detection: treat as detection failed and reset buffer so user can try again
                    self.last_detection_failed = True
                    self.last_error_message = "Độ tin cậy không đủ hoặc dự đoán mơ hồ"
                    print(f"[DETECTION REJECTED] confidence={confidence:.3f}, uncertainty={uncertainty:.3f}")
                    # reset buffer/state to allow retry
                    self.frame_buffer.clear()
                    self.buffer_locked = False
                    self.letter_predicted = False
                    self.current_letter = ""
                    self.letter_confidence = 0.0
                    self.hand_present_time = None

        return frame

    def get_sentence(self):
        """Return full sentence"""
        return self.sentence

    def reset(self):
        """Reset all"""
        self.sentence = ""
        self.current_word = ""
        self.current_letter = ""
        self.last_predicted_letter = ""
        self.hand_detected = False
        self.hand_count = 0
        self.no_hand_count = 0
        self.frame_buffer.clear()
        self.buffer_locked = False
        self.letter_predicted = False
        self.hand_present_time = None
        self.no_hand_time = None
        self.last_detection_time = 0
        self.letter_confidence = 0.0
        self.detected_text = ""
        self.last_detection_failed = False
        self.last_error_message = ""
        print("[RESET] OK\n")
    
    def commit_word(self):
        """Convert Telex and push to sentence"""
        if not self.current_word:
            return ""

        # Telex convert
        converted = self.telex.convert(self.current_word)

        # Append into sentence
        if self.sentence:
            self.sentence += " " + converted
        else:
            self.sentence = converted

        # Reset
        self.current_word = ""
        return converted

