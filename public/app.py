from flask import Flask, render_template, Response, request, jsonify, session, redirect, url_for
import cv2
import os
import json
import numpy as np
import time
from utils.face_blink_proc import FaceBlinkProcessor
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# 1. Load Data
df = pd.read_csv('biometric_data.csv')
X = df.drop('label', axis=1)
y = df['label']

# 2. Setup Model and Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = SVC(kernel='rbf', C=1.0, class_weight='balanced')

# 3. Calculate Learning Curve
train_sizes, train_scores, test_scores = learning_curve(
    model, X_scaled, y, cv=5, scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10), random_state=42
)

# Calculate mean and standard deviation
train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

# 4. Plotting
plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training Accuracy")
plt.plot(train_sizes, test_mean, 's-', color="g", label="Cross-Validation Accuracy")

plt.title("Model Learning Curve (Accuracy vs Dataset Size)", fontsize=12)
plt.xlabel("Number of Training Samples", fontsize=10)
plt.ylabel("Accuracy Score", fontsize=10)
plt.legend(loc="best")
plt.grid(True, linestyle='--', alpha=0.7)
plt.ylim(0.4, 1.05)

# Save the graph
plt.savefig('accuracy_graph.png', dpi=300)
print("Graph saved as accuracy_graph.png")
plt.show()

def log_to_csv(face_dist, blink_count_diff, avg_dur_diff, avg_gap_diff, total_time_diff, label):
    file_exists = os.path.isfile('biometric_data.csv')
    with open('biometric_data.csv', mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            # Added new columns for more detailed timing
            writer.writerow([
                'face_dist',
                'blink_count_diff',
                'avg_dur_diff',
                'avg_gap_diff',
                'total_time_diff',
                'label'
            ])

        writer.writerow([
            face_dist,
            blink_count_diff,
            avg_dur_diff,
            avg_gap_diff,
            total_time_diff,
            label
        ])

app = Flask(__name__)
app.secret_key = "hci_project_secure"
processor = FaceBlinkProcessor()
camera = cv2.VideoCapture(0)

rec_state = {"active": False, "mode": None, "user": None, "data": [], "last_signature": None}


def gen_frames():
    global rec_state
    blink_active = False
    blink_start = 0
    last_blink_end = 0

    while True:
        success, frame = camera.read()
        if not success: break

        ear, signature = processor.process_frame(frame)
        rec_state["last_signature"] = signature

        if rec_state["active"]:
            color = (0, 0, 255) if ear < 0.2 else (0, 255, 0)
            cv2.putText(frame, f"RECORDING: {rec_state['mode'].upper()}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            if ear < 0.2:
                if not blink_active:
                    blink_start = time.time()
                    blink_active = True
            else:
                if blink_active:
                    duration = time.time() - blink_start
                    gap = 0 if not rec_state["data"] else time.time() - last_blink_end
                    rec_state["data"].append({"duration": round(duration, 2), "gap": round(gap, 2)})
                    last_blink_end = time.time()
                    blink_active = False

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/')
def index(): return render_template('index.html')


@app.route('/video_feed')
def video_feed(): return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/register')
def reg_page(): return render_template('register.html')


@app.route('/login')
def log_page(): return render_template('login.html')


@app.route('/start_session', methods=['POST'])
def start_session():
    global rec_state
    data = request.json
    rec_state.update({"active": True, "mode": data['mode'], "user": data['username'], "data": []})
    return jsonify({"status": "started"})


@app.route('/stop_session', methods=['POST'])
def stop_session():
    global rec_state
    rec_state["active"] = False
    user_path = os.path.join("users_data", rec_state["user"])

    if rec_state["last_signature"] is None:
        return jsonify({"status": "Error: No face detected"})

    if rec_state["mode"] == "register":
        # ... (Registration code remains the same as before) ...
        os.makedirs(user_path, exist_ok=True)
        np.save(os.path.join(user_path, "face_geom.npy"), np.array(rec_state["last_signature"]))
        with open(os.path.join(user_path, "blink.json"), "w") as f:
            json.dump(rec_state["data"], f)
        return jsonify({"status": "Registered Successfully"})

    else:  # LOGIN MODE
        if not os.path.exists(user_path):
            return jsonify({"status": "User not found"})

        # Load Saved Pattern
        saved_geom = np.load(os.path.join(user_path, "face_geom.npy"))
        with open(os.path.join(user_path, "blink.json"), "r") as f:
            saved_blink = json.load(f)

        current_blink = rec_state["data"]

        # --- FEATURE EXTRACTION ---

        # 1. Face Distance
        dist = np.linalg.norm(saved_geom - np.array(rec_state["last_signature"]))

        # 2. Blink Count Difference
        blink_count_diff = abs(len(saved_blink) - len(current_blink))

        # 3. Average Duration Difference (Speed of the blink itself)
        avg_saved_dur = np.mean([b['duration'] for b in saved_blink]) if saved_blink else 0
        avg_curr_dur = np.mean([b['duration'] for b in current_blink]) if current_blink else 0
        avg_dur_diff = abs(avg_saved_dur - avg_curr_dur)

        # 4. Average Gap Difference (Speed between blinks)
        avg_saved_gap = np.mean([b['gap'] for b in saved_blink if b['gap'] > 0]) if len(saved_blink) > 1 else 0
        avg_curr_gap = np.mean([b['gap'] for b in current_blink if b['gap'] > 0]) if len(current_blink) > 1 else 0
        avg_gap_diff = abs(avg_saved_gap - avg_curr_gap)

        # 5. Total Pattern Time Difference
        total_saved_time = sum([b['duration'] + b['gap'] for b in saved_blink])
        total_curr_time = sum([b['duration'] + b['gap'] for b in current_blink])
        total_time_diff = abs(total_saved_time - total_curr_time)

        # Log to CSV with new features
        label = request.json.get('label', 0)
        log_to_csv(
            round(dist, 4),
            blink_count_diff,
            round(avg_dur_diff, 4),
            round(avg_gap_diff, 4),
            round(total_time_diff, 4),
            label
        )

        # Basic logic for response (you can still use this until you train your ML model)
        face_match = dist < 0.12  # Tightened from 0.15
        blink_match = blink_count_diff == 0 and avg_dur_diff < 0.1

        if face_match and blink_match:
            session["user"] = rec_state["user"]
            return jsonify({"status": "success", "info": "Detailed features logged"})

        return jsonify({"status": "failed", "info": "Detailed features logged"})

@app.route('/dashboard')
def dashboard():
    if "user" in session: return render_template('dashboard.html', user=session["user"])
    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(debug=True, threaded=True)