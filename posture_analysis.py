import cv2
import dlib
import mediapipe as mp
import numpy as np
from deepface import DeepFace
import time
from mtcnn import MTCNN
from datetime import datetime
import queue
from threading import Thread, Lock
import concurrent.futures

# Constants
WEBCAM_WIDTH = 640
WEBCAM_HEIGHT = 480
PROCESS_EVERY_N_FRAMES = 2
DISPLAY_FPS = 30
ANALYSIS_WINDOW = 10
TRAINING_IMAGES_PATH = r"C:\Users\manoh\source\repos\face_recognization_final\Training_images"
FACE_LANDMARK_PATH = "shape_predictor_68_face_landmarks.dat"
TIMER_FONT = cv2.FONT_HERSHEY_SIMPLEX
TIMER_COLOR = (255, 255, 255)
OVERLAY_HEIGHT = 200
ENGAGEMENT_THRESHOLD = 60

# Student database
students_db = {
    "shanwaz": f"{TRAINING_IMAGES_PATH}/shanwaz.jpg",
    "manohar": f"{TRAINING_IMAGES_PATH}/manohar.jpg",
    "yk": f"{TRAINING_IMAGES_PATH}/yk.jpg",
    "ganesh": f"{TRAINING_IMAGES_PATH}/ganesh.jpg",
    "Chandrika": f"{TRAINING_IMAGES_PATH}/Chandrika.jpg",
    "Eesha": f"{TRAINING_IMAGES_PATH}/Eesha.jpg",
    "manohar1": f"{TRAINING_IMAGES_PATH}/manohar1.jpg"
}

class VideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)
        self.stream.set(cv2.CAP_PROP_FPS, DISPLAY_FPS)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame_queue = queue.Queue(maxsize=2)
        self.stopped = False
        self.lock = Lock()

    def start(self):
        Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            with self.lock:
                ret, frame = self.stream.read()
                if not ret:
                    self.stop()
                    break
                while not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        break
                self.frame_queue.put(frame)
            time.sleep(1/DISPLAY_FPS)

    def read(self):
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self.stopped = True
        self.stream.release()

class StudentAnalyzer:
    def __init__(self):
        self.setup_detectors()
        self.window_data = {}
        self.current_window_start = time.time()
        self.frame_count = 0
        self.known_faces = self.load_face_encodings()
        self.previous_summary = None
        self.timer_start = time.time()
        self.engagement_history = []
        self.window_results = {}

    def setup_detectors(self):
        self.face_detector = MTCNN()
        self.landmark_predictor = dlib.shape_predictor(FACE_LANDMARK_PATH)
        self.pose_detector = mp.solutions.pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            static_image_mode=False
        )

    def load_face_encodings(self):
        encodings = {}
        for name, path in students_db.items():
            try:
                embedding = DeepFace.represent(img_path=path, model_name="Facenet", enforce_detection=False)
                encodings[name] = embedding[0]["embedding"]
                print(f"Loaded {name}'s face data")
            except Exception as e:
                print(f"Error loading {name}: {e}")
        return encodings

    def analyze_head_pose(self, landmarks):
        nose = landmarks.part(30)
        left_eye = landmarks.part(36)
        right_eye = landmarks.part(45)
        
        eye_line = np.array([right_eye.x - left_eye.x, right_eye.y - left_eye.y])
        nose_line = np.array([nose.x - (left_eye.x + right_eye.x)/2, 
                            nose.y - (left_eye.y + right_eye.y)/2])
        
        angle = np.arctan2(np.cross(eye_line, nose_line), np.dot(eye_line, nose_line))
        angle_degrees = np.degrees(angle)
        
        if abs(angle_degrees) > 30:
            return "Looking Side"
        elif nose_line[1] > 10:
            return "Looking Down"
        elif nose_line[1] < -10:
            return "Looking Up"
        return "Forward"

    def analyze_eye_state(self, landmarks):
        def eye_aspect_ratio(eye_points):
            points = [landmarks.part(p) for p in eye_points]
            vertical_dist1 = np.linalg.norm(np.array([points[1].x - points[5].x, points[1].y - points[5].y]))
            vertical_dist2 = np.linalg.norm(np.array([points[2].x - points[4].x, points[2].y - points[4].y]))
            horizontal_dist = np.linalg.norm(np.array([points[0].x - points[3].x, points[0].y - points[3].y]))
            ear = (vertical_dist1 + vertical_dist2) / (2.0 * horizontal_dist) if horizontal_dist > 0 else 0
            return ear

        left_ear = eye_aspect_ratio(range(36, 42))
        right_ear = eye_aspect_ratio(range(42, 48))
        avg_ear = (left_ear + right_ear) / 2.0
        return "Closed" if avg_ear < 0.2 else "Open"

    def analyze_body_pose(self, pose_results):
        if not pose_results.pose_landmarks:
            return "Unknown"
        
        landmarks = pose_results.pose_landmarks.landmark
        shoulder_slope = abs(landmarks[11].y - landmarks[12].y)
        spine_alignment = abs(landmarks[0].x - landmarks[24].x)
        
        return "Unstable" if (shoulder_slope > 0.08 or spine_alignment > 0.08) else "Stable"

    def calculate_engagement(self, head_pose, eye_state, body_pose):
        score = 0
        
        if head_pose == "Forward": 
            score += 40
        elif head_pose in ["Looking Up", "Looking Down"]: 
            score += 20
        
        if eye_state == "Open": 
            score += 35
        
        if body_pose == "Stable": 
            score += 25
        
        status = "Engaged" if score >= 60 else "Disengaged"
        
        return {
            'score': score,
            'status': status
        }

    def analyze_frame(self, frame):
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.current_window_start >= ANALYSIS_WINDOW:
            self.summarize_window()
            self.window_data = {}
            self.current_window_start = current_time
            self.timer_start = current_time

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.face_detector.detect_faces(rgb_frame)
        pose_results = self.pose_detector.process(rgb_frame)
        
        results = []
        for face in faces:
            try:
                result = self.process_face(frame, face, pose_results)
                if result:
                    results.append(result)
                    if result['name'] not in self.window_data:
                        self.window_data[result['name']] = []
                    self.window_data[result['name']].append(result['metrics']['engagement']['status'])
            except Exception as e:
                print(f"Error processing face: {e}")
                
        return results, self.create_info_overlay(results)

    def process_face(self, frame, face_data, pose_results):
        x, y, w, h = face_data['box']
        face_img = frame[y:y+h, x:x+w]
        name = self.identify_person(face_img)
        
        if name != "Unknown":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rect = dlib.rectangle(x, y, x+w, y+h)
            landmarks = self.landmark_predictor(gray, rect)
            
            head_pose = self.analyze_head_pose(landmarks)
            eye_state = self.analyze_eye_state(landmarks)
            body_pose = self.analyze_body_pose(pose_results)
            
            engagement = self.calculate_engagement(head_pose, eye_state, body_pose)
        else:
            engagement = {'status': "Disengaged", 'score': 0}
            head_pose = eye_state = body_pose = "Unknown"
        
        return {
            'name': name,
            'bbox': (x, y, w, h),
            'metrics': {
                'head_pose': head_pose,
                'eye_state': eye_state,
                'body_pose': body_pose,
                'engagement': engagement
            }
        }

    def identify_person(self, face_img):
        try:
            embedding = DeepFace.represent(img_path=face_img, model_name="Facenet", enforce_detection=False)
            if not embedding:
                return "Unknown"
            
            face_embedding = embedding[0]["embedding"]
            best_match = "Unknown"
            best_score = 0.4
            
            for name, known_embedding in self.known_faces.items():
                score = np.dot(face_embedding, known_embedding) / (
                    np.linalg.norm(face_embedding) * np.linalg.norm(known_embedding)
                )
                if score > best_score:
                    best_score = score
                    best_match = name
            
            return best_match
        except:
            return "Unknown"

    def create_info_overlay(self, results):
        overlay = np.zeros((OVERLAY_HEIGHT, WEBCAM_WIDTH, 3), dtype=np.uint8)
        
        remaining_time = ANALYSIS_WINDOW - (time.time() - self.timer_start)
        timer_text = f"Time Remaining: {int(remaining_time)}s"
        cv2.putText(overlay, timer_text, (10, OVERLAY_HEIGHT - 30), 
                   TIMER_FONT, 0.7, TIMER_COLOR, 2)
        
        if self.previous_summary:
            cv2.putText(overlay, "Previous Window: " + self.previous_summary,
                       (10, OVERLAY_HEIGHT - 60), TIMER_FONT, 0.6, TIMER_COLOR, 2)

        if results:
            for i, result in enumerate(results):
                metrics = result['metrics']
                info_lines = [
                    f"Student: {result['name']}",
                    f"Head: {metrics['head_pose']}",
                    f"Eyes: {metrics['eye_state']}",
                    f"Body: {metrics['body_pose']}",
                    f"Status: {metrics['engagement']['status']} ({metrics['engagement']['score']}%)"
                ]
                
                x_offset = (i * WEBCAM_WIDTH // len(results)) + 10
                for j, line in enumerate(info_lines):
                    cv2.putText(overlay, line, (x_offset, 25 + j*25),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                              (255, 255, 255), 2)
        
        return overlay

    def summarize_window(self):
        summary_text = ""
        for name, engagements in self.window_data.items():
            if engagements:
                engaged_count = engagements.count("Engaged")
                total_frames = len(engagements)
                
                final_status = 'Engaged' if (engaged_count/total_frames) > 0.5 else 'Disengaged'
                engagement_rate = (engaged_count / total_frames) * 100
                
                summary_text += f"{name}: {final_status} ({engagement_rate:.1f}%) | "
                
                self.window_results[name] = {
                    'status': final_status,
                    'rate': engagement_rate
                }
        
        self.previous_summary = summary_text
        print("\n=== 10-Second Analysis Summary (Majority Voting) ===")
        print(summary_text)
        print("-" * 30)

def main():
    print("Starting Enhanced Student Engagement Analysis System...")
    analyzer = StudentAnalyzer()
    video_stream = VideoStream(0).start()
    time.sleep(2)
    
    try:
        while True:
            frame = video_stream.read()
            if frame is None:
                continue
            
            results, info_overlay = analyzer.analyze_frame(frame)
            
            if info_overlay is not None:
                display_frame = np.vstack([info_overlay, frame])
                
                for result in results:
                    x, y, w, h = result['bbox']
                    y += info_overlay.shape[0]
                    metrics = result['metrics']
                    name = result['name']
                    
                    color = (0, 255, 0) if name != "Unknown" and metrics['engagement']['status'] == "Engaged" else (0, 0, 255)
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                    
                    label = f"{name}: {metrics['engagement']['status']}"
                    cv2.putText(display_frame, label, (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                cv2.imshow('Enhanced Student Engagement Analysis', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        video_stream.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
