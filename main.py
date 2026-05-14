"""
Professional Head & Eye Gaze Direction Detector
- Uses MediaPipe Face Landmarker (tasks API)
- Separate head pose and eye gaze
- Real-time, low latency, high accuracy
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import face_landmarker
from mediapipe.tasks.python.vision.core import vision_task_running_mode
import time
import math
import winsound
from collections import deque

# ==================== CONFIGURATION ====================
MODEL_PATH = 'face_landmarker.task'
GAZE_SMOOTHING = 0.3          # EMA factor for gaze
HEAD_SMOOTHING = 0.2          # EMA factor for head angles
GAZE_CHANGE_BEEP = True        # Beep when gaze changes
HEAD_MOVEMENT_THRESHOLD = 5.0  # degrees – ignore gaze if head moves more
GAZE_HYSTERESIS = 0.05         # dead zone to avoid flicker
SHOW_DEBUG = True              # show technical overlays

# 3D model points for head pose (in mm, approx)
HEAD_3D_POINTS = np.array([
    [0.0, 0.0, 0.0],          # Nose tip (1)
    [0.0, -330.0, -65.0],     # Chin (152)
    [-225.0, 170.0, -135.0],  # Left eye corner (263)
    [225.0, 170.0, -135.0],   # Right eye corner (33)
    [-150.0, -150.0, -125.0], # Left mouth corner (61)
    [150.0, -150.0, -125.0]   # Right mouth corner (291)
], dtype=np.float64)

# Corresponding landmark indices in FaceLandmarker
HEAD_2D_INDICES = [1, 152, 263, 33, 61, 291]

# Eye & iris landmark indices (from 478-point model)
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
LEFT_EYE_BBOX = [33, 133, 157, 158, 159, 160, 161, 173]   # outer landmarks
RIGHT_EYE_BBOX = [362, 263, 387, 386, 385, 384, 398, 466]

# ==================== HELPERS ====================
def exponential_moving_average(new, old, alpha):
    if old is None:
        return new
    return alpha * new + (1 - alpha) * old

def get_head_pose(landmarks, frame_w, frame_h, camera_matrix, dist_coeffs):
    """Calculate head yaw, pitch, roll using solvePnP"""
    points_2d = []
    for idx in HEAD_2D_INDICES:
        if idx < len(landmarks):
            x = landmarks[idx].x * frame_w
            y = landmarks[idx].y * frame_h
            points_2d.append([x, y])
    points_2d = np.array(points_2d, dtype=np.float64)
    
    if points_2d.shape[0] < 6:
        return 0.0, 0.0, 0.0, None, None
    
    success, rvec, tvec = cv2.solvePnP(
        HEAD_3D_POINTS, points_2d, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0, 0.0, None, None
    
    rot_mat, _ = cv2.Rodrigues(rvec)
    # Euler angles (yaw, pitch, roll)
    sy = math.sqrt(rot_mat[0,0]**2 + rot_mat[1,0]**2)
    yaw = math.atan2(-rot_mat[2,0], sy)
    pitch = math.atan2(rot_mat[2,1], rot_mat[2,2])
    roll = math.atan2(-rot_mat[1,0], rot_mat[0,0])
    
    yaw_deg = yaw * 180 / math.pi
    pitch_deg = pitch * 180 / math.pi
    roll_deg = roll * 180 / math.pi
    
    return yaw_deg, pitch_deg, roll_deg, rot_mat, tvec

def get_eye_gaze(landmarks, frame_w, frame_h):
    """Calculate gaze direction from iris position inside eye"""
    # Left eye
    left_eye_center_x = np.mean([landmarks[i].x for i in LEFT_EYE_BBOX]) * frame_w
    left_eye_center_y = np.mean([landmarks[i].y for i in LEFT_EYE_BBOX]) * frame_h
    left_iris_x = np.mean([landmarks[i].x for i in LEFT_IRIS]) * frame_w
    left_iris_y = np.mean([landmarks[i].y for i in LEFT_IRIS]) * frame_h
    
    # Right eye
    right_eye_center_x = np.mean([landmarks[i].x for i in RIGHT_EYE_BBOX]) * frame_w
    right_eye_center_y = np.mean([landmarks[i].y for i in RIGHT_EYE_BBOX]) * frame_h
    right_iris_x = np.mean([landmarks[i].x for i in RIGHT_IRIS]) * frame_w
    right_iris_y = np.mean([landmarks[i].y for i in RIGHT_IRIS]) * frame_h
    
    # Normalised offsets (relative to eye size)
    left_eye_width = (landmarks[33].x - landmarks[133].x) * frame_w
    right_eye_width = (landmarks[263].x - landmarks[362].x) * frame_w
    if left_eye_width < 1e-5:
        left_eye_width = 1.0
    if right_eye_width < 1e-5:
        right_eye_width = 1.0
    
    dx_left = (left_iris_x - left_eye_center_x) / left_eye_width
    dy_left = (left_iris_y - left_eye_center_y) / left_eye_width
    dx_right = (right_iris_x - right_eye_center_x) / right_eye_width
    dy_right = (right_iris_y - right_eye_center_y) / right_eye_width
    
    # Combine both eyes (average)
    dx = (dx_left + dx_right) / 2
    dy = (dy_left + dy_right) / 2
    
    return dx, dy

def direction_from_vector(dx, dy, hysteresis=0.05):
    """Convert (dx, dy) to one of 8 directions + center"""
    abs_dx = abs(dx)
    abs_dy = abs(dy)
    if abs_dx < hysteresis and abs_dy < hysteresis:
        return "CENTER 🎯"
    
    # Horizontal
    if dx > hysteresis:
        h = "RIGHT"
    elif dx < -hysteresis:
        h = "LEFT"
    else:
        h = "CENTER"
    
    # Vertical
    if dy > hysteresis:
        v = "BOTTOM"
    elif dy < -hysteresis:
        v = "TOP"
    else:
        v = "CENTER"
    
    if h == "CENTER" and v == "CENTER":
        return "CENTER 🎯"
    elif h == "LEFT" and v == "CENTER":
        return "LEFT ⬅️"
    elif h == "RIGHT" and v == "CENTER":
        return "RIGHT ➡️"
    elif h == "CENTER" and v == "TOP":
        return "TOP ⬆️"
    elif h == "CENTER" and v == "BOTTOM":
        return "BOTTOM ⬇️"
    elif h == "LEFT" and v == "TOP":
        return "TOP-LEFT ↗️"
    elif h == "RIGHT" and v == "TOP":
        return "TOP-RIGHT ↖️"
    elif h == "LEFT" and v == "BOTTOM":
        return "BOTTOM-LEFT ↘️"
    elif h == "RIGHT" and v == "BOTTOM":
        return "BOTTOM-RIGHT ↙️"
    return "UNKNOWN ❓"

def play_beep(direction):
    """Sound feedback for each direction (different frequency)"""
    mapping = {
        "LEFT ⬅️": 800,
        "RIGHT ➡️": 1200,
        "TOP ⬆️": 1000,
        "BOTTOM ⬇️": 600,
        "TOP-LEFT ↗️": 900,
        "TOP-RIGHT ↖️": 1100,
        "BOTTOM-LEFT ↘️": 700,
        "BOTTOM-RIGHT ↙️": 1300,
        "CENTER 🎯": 500
    }
    freq = mapping.get(direction, 800)
    winsound.Beep(freq, 100)

# ==================== MAIN ====================
def main():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Camera matrix for head pose (assume 640x480 after resize)
    focal_length = 640.0
    camera_center = (320.0, 240.0)
    camera_matrix = np.array([[focal_length, 0, camera_center[0]],
                              [0, focal_length, camera_center[1]],
                              [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))
    
    # Load Face Landmarker
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = face_landmarker.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO
    )
    
    # State variables
    smoothed_yaw = None
    smoothed_pitch = None
    smoothed_roll = None
    last_head_yaw = None
    last_gaze_direction = None
    last_stable_gaze = "CENTER 🎯"
    last_beep_time = 0
    smoothed_dx = 0.0
    smoothed_dy = 0.0
    
    with face_landmarker.FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            results = landmarker.detect_for_video(mp_image, timestamp)
            
            # Default values
            head_dir_text = "No Face"
            gaze_dir_text = "No Face"
            head_moved = False
            
            if results.face_landmarks:
                landmarks = results.face_landmarks[0]
                
                # 1. Head pose
                yaw, pitch, roll, _, _ = get_head_pose(
                    landmarks, w, h, camera_matrix, dist_coeffs
                )
                smoothed_yaw = exponential_moving_average(yaw, smoothed_yaw, HEAD_SMOOTHING)
                smoothed_pitch = exponential_moving_average(pitch, smoothed_pitch, HEAD_SMOOTHING)
                smoothed_roll = exponential_moving_average(roll, smoothed_roll, HEAD_SMOOTHING)
                
                # Detect head movement
                if last_head_yaw is not None:
                    angle_diff = abs(smoothed_yaw - last_head_yaw)
                    if angle_diff > HEAD_MOVEMENT_THRESHOLD:
                        head_moved = True
                last_head_yaw = smoothed_yaw
                
                # Head direction text
                if abs(smoothed_yaw) < 15 and abs(smoothed_pitch) < 15:
                    head_dir_text = "Looking Straight 🧭"
                else:
                    h_dir = "LEFT" if smoothed_yaw < -15 else "RIGHT" if smoothed_yaw > 15 else ""
                    v_dir = "UP" if smoothed_pitch < -15 else "DOWN" if smoothed_pitch > 15 else ""
                    head_dir_text = f"{v_dir} {h_dir}".strip() or "Tilted"
                
                # 2. Eye gaze (relative to head)
                dx, dy = get_eye_gaze(landmarks, w, h)
                # Smooth gaze
                smoothed_dx = exponential_moving_average(dx, smoothed_dx, GAZE_SMOOTHING)
                smoothed_dy = exponential_moving_average(dy, smoothed_dy, GAZE_SMOOTHING)
                
                raw_gaze_dir = direction_from_vector(smoothed_dx, smoothed_dy, GAZE_HYSTERESIS)
                
                # Only update gaze if head is stable (not moved)
                if not head_moved:
                    gaze_dir_text = raw_gaze_dir
                    if GAZE_CHANGE_BEEP and gaze_dir_text != last_gaze_direction:
                        current_time = time.time()
                        if current_time - last_beep_time > 0.2:  # debounce
                            play_beep(gaze_dir_text)
                            last_beep_time = current_time
                        last_gaze_direction = gaze_dir_text
                        last_stable_gaze = gaze_dir_text
                else:
                    gaze_dir_text = f"{last_stable_gaze} (head moved)"
            else:
                # No face – reset smoothing
                smoothed_yaw = None
                smoothed_pitch = None
                smoothed_roll = None
                last_head_yaw = None
                last_gaze_direction = None
                smoothed_dx = 0.0
                smoothed_dy = 0.0
            
            # ==================== DRAWING ====================
            # Background for text
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (550, 150), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
            
            cv2.putText(frame, f"HEAD: {head_dir_text}", (20, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"EYE GAZE: {gaze_dir_text}", (20, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display head angles with None check
            if smoothed_yaw is not None and smoothed_pitch is not None and smoothed_roll is not None:
                cv2.putText(frame, f"Head Angles: Yaw={smoothed_yaw:.1f}° Pitch={smoothed_pitch:.1f}° Roll={smoothed_roll:.1f}°",
                           (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            else:
                cv2.putText(frame, "Head Angles: Detecting face...",
                           (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            if SHOW_DEBUG and results.face_landmarks:
                # Draw eye & iris points
                landmarks = results.face_landmarks[0]
                for idx in LEFT_IRIS + RIGHT_IRIS:
                    x = int(landmarks[idx].x * w)
                    y = int(landmarks[idx].y * h)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                for idx in LEFT_EYE_BBOX + RIGHT_EYE_BBOX:
                    x = int(landmarks[idx].x * w)
                    y = int(landmarks[idx].y * h)
                    cv2.circle(frame, (x, y), 1, (255, 0, 0), -1)
            
            # Head pose indicator (2D arrow) - with existence check
            if smoothed_yaw is not None and smoothed_pitch is not None:
                center = (w - 80, h - 80)
                radius = 50
                cv2.circle(frame, center, radius, (100,100,100), 2)
                # Map yaw/pitch to position
                px = center[0] + int(smoothed_yaw / 90 * radius)
                py = center[1] + int(smoothed_pitch / 90 * radius)
                # Clamp to circle radius
                dx_ind = px - center[0]
                dy_ind = py - center[1]
                dist_ind = math.sqrt(dx_ind**2 + dy_ind**2)
                if dist_ind > radius:
                    px = center[0] + int(dx_ind * radius / dist_ind)
                    py = center[1] + int(dy_ind * radius / dist_ind)
                cv2.circle(frame, (px, py), 8, (0, 255, 255), -1)
                cv2.putText(frame, "HEAD", (center[0]-20, center[1]-60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
            
            cv2.imshow("Professional Head & Eye Gaze Tracker", cv2.flip(frame, 1))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()