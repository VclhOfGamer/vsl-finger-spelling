from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os
import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

from detector import ASLFingerspellingDetector

app = Flask(__name__)
CORS(app, resources={
    r"/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"], "allow_headers": ["Content-Type"]}
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.tflite")
INFERENCE_ARGS_PATH = os.path.join(BASE_DIR, "inference_args.json")

print(f"Model: {MODEL_PATH}")

detector = ASLFingerspellingDetector(
    model_path=MODEL_PATH,
    inference_args_path=INFERENCE_ARGS_PATH
)

predictions_list = []
waiting_for_selection = False

@app.post("/predict")
def predict_frame():
    global predictions_list, waiting_for_selection

    # If currently paused waiting for user selection, just return the paused state
    if waiting_for_selection:
        return jsonify({
            "letter": detector.current_letter,
            "confidence": float(detector.letter_confidence),
            "current_word": detector.current_word,
            "sentence": detector.get_sentence(),
            "buffer_size": len(detector.frame_buffer),
            "hand_detected": detector.hand_detected,
            "predictions": predictions_list,
            "waiting_for_selection": True,
            "detection_failed": False
        })

    if "frame" not in request.files:
        return jsonify({"error": "No frame"}), 400

    try:
        file = request.files["frame"].read()
        np_arr = np.frombuffer(file, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        detector.process_frame(frame)

        # If detector reported a detection failure (low confidence), inform frontend
        if detector.last_detection_failed:
            # reset the flag so we don't repeatedly report on next frame
            msg = detector.last_error_message or "Không phát hiện được chữ cái"
            detector.last_detection_failed = False
            detector.last_error_message = ""
            return jsonify({
                "letter": detector.current_letter,
                "confidence": float(detector.letter_confidence),
                "current_word": detector.current_word,
                "sentence": detector.get_sentence(),
                "buffer_size": len(detector.frame_buffer),
                "hand_detected": detector.hand_detected,
                "predictions": [],
                "waiting_for_selection": False,
                "detection_failed": True,
                "error_message": msg
            })

        # TRIGGER: when buffer locked and detector has produced a suggested letter (but not committed)
        if (not waiting_for_selection) and detector.buffer_locked and detector.letter_predicted:
            predictions_list = get_top_predictions()
            # If no valid predictions -> failure
            if not predictions_list or len(predictions_list) == 0:
                print(f"\n[DETECTION FAILED]")
                print(f" Buffer: {len(detector.frame_buffer)}/10")
                print(f" Word: '{detector.current_word}'")
                print(f" Không phát hiện được chữ cái hợp lệ")
                print("[RESET BUFFER]\n")
                detector.frame_buffer.clear()
                detector.buffer_locked = False
                detector.letter_predicted = False
                detector.hand_present_time = None
                return jsonify({
                    "letter": detector.current_letter,
                    "confidence": float(detector.letter_confidence),
                    "current_word": detector.current_word,
                    "sentence": detector.get_sentence(),
                    "buffer_size": len(detector.frame_buffer),
                    "hand_detected": detector.hand_detected,
                    "predictions": [],
                    "waiting_for_selection": False,
                    "detection_failed": True,
                    "error_message": "Không phát hiện được chữ cái"
                })

            # Valid predictions: pause and return options
            waiting_for_selection = True
            print(f"\n[PREDICTIONS TRIGGERED]")
            print(f" Buffer: {len(detector.frame_buffer)}/10")
            print(f" Word: '{detector.current_word}'")
            print(f" Options:")
            for i, p in enumerate(predictions_list, 1):
                print(f" {i}. {p['word']} ({p['confidence']:.1%})")
            print("[PAUSED]\n")
            return jsonify({
                "letter": detector.current_letter,
                "confidence": float(detector.letter_confidence),
                "current_word": detector.current_word,
                "sentence": detector.get_sentence(),
                "buffer_size": len(detector.frame_buffer),
                "hand_detected": detector.hand_detected,
                "predictions": predictions_list,
                "waiting_for_selection": True,
                "detection_failed": False
            })

        # Default return (normal running)
        return jsonify({
            "letter": detector.current_letter,
            "confidence": float(detector.letter_confidence),
            "current_word": detector.current_word,
            "sentence": detector.get_sentence(),
            "buffer_size": len(detector.frame_buffer),
            "hand_detected": detector.hand_detected,
            "predictions": [],
            "waiting_for_selection": False,
            "detection_failed": False
        })

    except Exception as e:
        print(f"[ERROR] predict: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

def get_top_predictions():
    """Lấy TOP 5 predictions"""
    if len(detector.frame_buffer) < detector.BUFFER_SIZE:
        return []
    try:
        inputs = np.stack(list(detector.frame_buffer), axis=0).astype(np.float32)
        output = detector.prediction_fn(inputs=inputs)
        predictions = output['outputs']
        if predictions.size == 0:
            return []
        first_frame_preds = predictions[0]
        top_5_indices = np.argsort(first_frame_preds)[-5:][::-1]
        top_5_scores = first_frame_preds[top_5_indices]
        candidates = []
        for idx, score in zip(top_5_indices, top_5_scores):
            char = detector.rev_character_map.get(int(idx), '')
            if char and char.strip() and char.isalpha():
                candidates.append({
                    "word": char.upper(),
                    "confidence": float(score)
                })
        candidates.sort(key=lambda x: x['confidence'], reverse=True)
        return candidates[:5]
    except Exception as e:
        print(f"[ERROR] get_top_predictions: {e}")
        import traceback
        traceback.print_exc()
        return []

@app.post("/finish_word")
def finish_word():
    """Hoàn thành từ hiện tại, convert TELEX và đưa xuống câu"""
    global predictions_list, waiting_for_selection

    if not detector.current_word.strip():
        return jsonify({"status": "no_word", "sentence": detector.get_sentence()})

    raw_word = detector.current_word.strip()
    try:
        converted = detector.telex.convert(raw_word)
    except:
        converted = raw_word  
    print(f"\n[WORD FINISHED] Raw: '{raw_word}'  →  Vietnamese: '{converted}'")
    # Append vào câu
    if detector.sentence:
        detector.sentence += " " + converted
    else:
        detector.sentence = converted

    print(f" Sentence updated → '{detector.sentence}'")

    # Reset word state
    detector.current_word = ""
    detector.current_letter = ""
    detector.letter_confidence = 0.0
    detector.frame_buffer.clear()
    detector.buffer_locked = False
    detector.letter_predicted = False
    detector.last_detection_time = 0
    detector.hand_present_time = None
    predictions_list = []
    waiting_for_selection = False

    return jsonify({
        "status": "ok",
        "converted_word": converted,
        "sentence": detector.get_sentence()
    })


@app.post("/select_word")
def select_word():
    """Chọn chữ cái từ predictions"""
    global predictions_list, waiting_for_selection
    data = request.get_json()
    selected = data.get("word", "")
    if not selected:
        return jsonify({"error": "No word"}), 400

    print(f"\n[SELECTED] '{selected}'")

    # COMMIT selected letter into current_word (we didn't append earlier)
    detector.current_word += selected
    # Reset state to resume detection
    detector.current_letter = ""
    detector.letter_confidence = 0.0
    detector.frame_buffer.clear()
    detector.buffer_locked = False
    detector.letter_predicted = False
    detector.last_detection_time = 0
    detector.hand_present_time = None
    predictions_list = []
    waiting_for_selection = False

    print(f"[RESUMED] Current word: '{detector.current_word}'\n")
    return jsonify({"status": "ok", "current_word": detector.current_word})

@app.post("/reject_predictions")
def reject_predictions():
    """Bỏ qua predictions và tiếp tục"""
    global predictions_list, waiting_for_selection
    print("\n[REJECTED]")
    detector.current_letter = ""
    detector.frame_buffer.clear()
    detector.buffer_locked = False
    detector.letter_predicted = False
    detector.last_detection_time = 0
    detector.hand_present_time = None
    predictions_list = []
    waiting_for_selection = False
    print("[RESUMED]\n")
    return jsonify({"status": "ok"})

@app.post("/reset")
def reset_detector():
    """Reset toàn bộ"""
    global predictions_list, waiting_for_selection
    detector.reset()
    predictions_list = []
    waiting_for_selection = False
    print("[RESET]\n")
    return jsonify({"status": "ok"})

@app.get("/status")
def get_status():
    """Debug endpoint"""
    return jsonify({
        "buffer_size": len(detector.frame_buffer),
        "buffer_locked": detector.buffer_locked,
        "hand_detected": detector.hand_detected,
        "current_word": detector.current_word,
        "sentence": detector.get_sentence(),
        "waiting_for_selection": waiting_for_selection,
        "predictions_count": len(predictions_list)
    })

if __name__ == "__main__":
    print("Server ready: http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
