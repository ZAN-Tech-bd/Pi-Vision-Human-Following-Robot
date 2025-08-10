"""
Real-time human detection from a live camera feed using a pretrained YOLO model (supports YOLOv8 or the newer YOLOv10).

How it works
------------
1. Loads a pretrained YOLO model (default: yolov10n). You can pass the path
   to a custom model checkpoint if you have fine-tuned weights.
2. Captures frames from a webcam (default index 0).
3. Runs object detection on each frame, filtering for the "person" class.
4. Draws bounding-boxes and confidence scores around detected people.
5. Sends motor control commands via serial to Arduino with L298N.
6. Press the **q** key to quit.

Prerequisites
-------------
Install dependencies with:
    pip install -r requirements.txt

Example
-------
    python human_detection_live.py --source 0 --model yolov10n.pt --conf 0.4

Options
-------
--source   Webcam index or video file/stream URL.
--model    Path to a YOLO checkpoint (default: yolov10n.pt).
--conf     Confidence threshold for displaying detections.
--close_cm      Distance < this value → "Close" (default 340)
--far_cm        Distance > this value → "Far"   (default 455)
--center_margin Fraction of frame width that's treated as center band (default 0.15)
--idle_thresh   Pixel displacement below which a person is considered idle (default 20)
--device        Device to use: "cpu", "cuda", or a CUDA device index (e.g. 0).
--serial_port   Serial port for Arduino communication (default: COM3)
--baud_rate     Baud rate for serial communication (default: 9600)
"""
import argparse
from pathlib import Path
import serial
import time


import cv2
import math
import numpy as np
from ultralytics import YOLO


class PIDController:
    """PID Controller for precise motor control."""
    
    def __init__(self, kp=1.0, ki=0.0, kd=1.0, setpoint=0.0):
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        self.setpoint = setpoint  # Target value
        
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()
        
    def update(self, current_value):
        """Update PID controller and return control output."""
        current_time = time.time()
        dt = current_time - self.last_time
        
        if dt <= 0.0:
            return 0.0
            
        # Calculate error
        error = self.setpoint - current_value
        
        # Proportional term
        proportional = self.kp * error
        
        # Integral term
        self.integral += error * dt
        integral_term = self.ki * self.integral
        
        # Derivative term
        derivative = (error - self.previous_error) / dt
        derivative_term = self.kd * derivative
        
        # Calculate output
        output = proportional + integral_term + derivative_term
        
        # Store values for next iteration
        self.previous_error = error
        self.last_time = current_time
        
        return output
        
    def reset(self):
        """Reset PID controller state."""
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Real-time human detection with YOLO")
    parser.add_argument("--source", type=str, default="0", help="Webcam index or video file/stream URL")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model checkpoint (v8/v10)")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--close_cm", type=float, default=340.0, help="Distance below this (cm) considered 'Close'")
    parser.add_argument("--far_cm", type=float, default=455.0, help="Distance above this (cm) considered 'Far'")
    parser.add_argument("--idle_thresh", type=float, default=20.0, help="Pixel movement below this is considered idle")
    parser.add_argument("--avg_height_cm", type=float, default=170.0, help="Assumed real human height in cm")
    parser.add_argument("--focal_px", type=float, default=900.0, help="Camera focal length in pixels (calibrate for accuracy)")
    parser.add_argument("--center_margin", type=float, default=0.25, help="Fraction of frame width considered center band (wider for PID stability)")
    parser.add_argument("--serial_port", type=str, default="/dev/ttyUSB0", help="Serial port for Arduino (e.g., COM3, /dev/ttyUSB0)")
    parser.add_argument("--baud_rate", type=int, default=9600, help="Baud rate for serial communication")
    parser.add_argument("--frame_skip", type=int, default=2, help="Process every Nth frame (higher = faster, lower = smoother)")
    parser.add_argument("--img_size", type=int, default=224, help="Input image size (smaller = faster, larger = more accurate)")
    parser.add_argument("--camera_width", type=int, default=640, help="Camera capture width (smaller = faster)")
    parser.add_argument("--camera_height", type=int, default=480, help="Camera capture height (smaller = faster)")
    parser.add_argument("--single_person", action="store_true", default=True, help="Track only one person (best detection)")
    parser.add_argument("--person_priority", type=str, default="confidence", choices=["confidence", "center", "size"], help="Priority for selecting person (confidence/center/size)")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
        help='Device to run the model on ("cpu", "cuda", or CUDA device index)',
    )
    
    # PID Controller parameters
    parser.add_argument("--pid_kp", type=float, default=1.8, help="PID Proportional gain (default: 0.8)")
    parser.add_argument("--pid_ki", type=float, default=0.1, help="PID Integral gain (default: 0.1)")
    parser.add_argument("--pid_kd", type=float, default=4.2, help="PID Derivative gain (default: 0.2)")
    parser.add_argument("--enable_pid", action="store_true", help="Enable PID controller for precise tracking")

    # Safety stop ratio within the Close threshold
    parser.add_argument("--close_stop_ratio", type=float, default=0.8, help="Stop when distance < close_cm * ratio (default: 0.8)")

    # Differential-drive kinematics parameters
    parser.add_argument("--use_kinematics", action="store_true", help="Use kinematics to compute left/right PWMs (sends M<l>,<r>)")
    parser.add_argument("--wheel_base", type=float, default=0.18, help="Wheel base L in meters (distance between wheels)")
    parser.add_argument("--wheel_radius", type=float, default=0.033, help="Wheel radius R in meters")
    parser.add_argument("--lin_kp", type=float, default=0.9, help="Linear velocity gain from distance error")
    parser.add_argument("--ang_kp", type=float, default=0.015, help="Angular velocity gain from horizontal error (pixels)")
    parser.add_argument("--pwm_scale", type=float, default=140.0, help="PWM per m/s for v mapping")
    parser.add_argument("--pwm_turn_scale", type=float, default=170.0, help="PWM per rad/s for ω mapping")
    
    return parser.parse_args()


def open_capture(source: str, width: int = 640, height: int = 480) -> object:
    """Create a cv2.VideoCapture; if the provided source fails, try available /dev/video* devices."""

    def try_open(s: str):
        cap = cv2.VideoCapture(int(s)) if s.isdigit() else cv2.VideoCapture(s)
        if not cap.isOpened():
            return None
        # Set camera resolution for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Verify by grabbing a frame quickly
        ok, _ = cap.read()
        if not ok:
            cap.release()
            return None
        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"Camera ready at: {actual_width:.0f}x{actual_height:.0f}")
        return cap

    # If source indicates auto, skip direct open and scan
    if source.lower() != "auto":
        cap = try_open(source)
        if cap is not None:
            return cap

    # Fallback: scan available /dev/video* devices
    try:
        import glob
        candidates = sorted(glob.glob('/dev/video*'))
    except Exception:
        candidates = []

    for dev in candidates:
        cap = try_open(dev)
        if cap is not None:
            print(f"Fell back to camera device: {dev}")
            return cap

    # Final fallback: Raspberry Pi Picamera2 if available
    try:
        from picamera2 import Picamera2  # type: ignore
        class Picam2Capture:
            def __init__(self, w: int, h: int):
                self.picam2 = Picamera2()
                cfg = self.picam2.create_video_configuration(main={"size": (w, h), "format": "RGB888"})
                self.picam2.configure(cfg)
                self.picam2.start()
                time.sleep(0.3)
                print(f"Picamera2 started at: {w}x{h}")
            def read(self):
                frame = self.picam2.capture_array()
                return True, frame
            def release(self):
                try:
                    self.picam2.stop()
                except Exception:
                    pass
        print("Falling back to Picamera2 pipeline…")
        return Picam2Capture(width, height)
    except Exception as e:
        print(f"Warning: Unable to open video source {source} and no /dev/video* device worked; Picamera2 fallback failed: {e}")
        # Return a dummy capture that will fail reads gracefully so main can exit cleanly
        class DummyCap:
            def read(self):
                time.sleep(0.05)
                return False, None
            def release(self):
                pass
        return DummyCap()


def open_serial_connection(port: str, baud_rate: int) -> serial.Serial:
    """Open serial connection to Arduino."""
    try:
        ser = serial.Serial(port, baud_rate, timeout=1)
        time.sleep(2)  # Wait for Arduino to reset
        print(f"Serial connection established on {port}")
        return ser
    except serial.SerialException as e:
        print(f"Failed to open serial port {port}: {e}")
        print("Continuing without motor control...")
        return None


def send_motor_command(ser: serial.Serial, command: str):
    """Send motor command to Arduino with error handling."""
    if not command or len(command) == 0:
        print("Warning: Empty command, ignoring")
        return
        
    if ser and ser.is_open:
        try:
            # Send command with newline (Arduino expects line-terminated commands)
            ser.write((command + '\n').encode())
            ser.flush()  # Ensure data is sent immediately
            print(f"Sent command: {command}")
        except (serial.SerialException, OSError, ValueError) as e:
            print(f"Serial communication error: {e}")
            print(f"Failed command: {command}")
        except Exception as e:
            print(f"Unexpected error in send_motor_command: {e}")
            print(f"Command: {command}")
    else:
        print(f"Would send command: {command} (Serial not available)")

def send_wheel_pwms(ser: serial.Serial, left_pwm: int, right_pwm: int):
    left_pwm = int(max(-255, min(255, left_pwm)))
    right_pwm = int(max(-255, min(255, right_pwm)))
    send_motor_command(ser, f"M{left_pwm},{right_pwm}")

def send_distance_and_error(ser: serial.Serial, distance_cm: float, error_pixels: int):
    """Send distance and position error to Arduino for advanced control."""
    # Clamp values to reasonable ranges
    distance_cm = max(10, min(500, distance_cm))  # 10cm to 500cm
    error_pixels = max(-200, min(200, error_pixels))  # -200px to +200px
    
    # Format: D[distance]E[error] (D150E-050)
    command = f"D{int(distance_cm)}E{error_pixels:+04d}"
    
    send_motor_command(ser, command)

def send_human_error(ser: serial.Serial, error_pixels: int):
    """Send human position error to Arduino in line-follower format (legacy)."""
    # Clamp error to reasonable range
    error_pixels = max(-200, min(200, error_pixels))
    
    # Format: E+050 or E-025 (always 3 digits with sign)
    if error_pixels >= 0:
        command = f"E+{error_pixels:03d}"
    else:
        command = f"E{error_pixels:04d}"  # Negative sign included in format
    
    send_motor_command(ser, command)









def determine_motor_command_simple(horiz_state: str, dist_state: str, motion_state: str) -> str:
    """Simple logic: turn towards person when off-center; go forward when centered; stop if too close and centered."""
    # Centered: stop if too close, otherwise go forward
    if "Center" in horiz_state:
        return "S" if dist_state == "Close" else "F"

    # Off-center: turn towards the person (Left → L, Right → R)
    if "Left" in horiz_state:
        return "L"
    if "Right" in horiz_state:
        return "R"

    return "S"  # Fallback


def determine_motor_command_pid(pid_horizontal, pid_distance, cx, cy, frame_width, frame_height, dist_cm, close_cm, far_cm) -> str:
    """PID-based motor command with precise PWM control for smooth centering."""
    
    # Calculate horizontal error (center of frame = 0 error)
    center_x = frame_width // 2
    horizontal_error = cx - center_x  # Positive = person is right, Negative = person is left
    
    # Calculate distance error (target distance = middle between close and far)
    target_distance = (close_cm + far_cm) / 2
    distance_error = dist_cm - target_distance  # Positive = too far, Negative = too close
    
    # Get PID outputs
    horizontal_output = pid_horizontal.update(horizontal_error)
    distance_output = pid_distance.update(distance_error)
    
    # If too close, prioritize stopping (80% of close threshold)
    if dist_cm < close_cm * 0.8:
        return "S"
    
    # Convert PID outputs to precise PWM motor commands
    # Horizontal control (turning) - Priority for centering
    if abs(horizontal_output) > 15:  # Reduced dead zone for more responsive centering
        # Map horizontal error to PWM value (40-120 range for smooth turning)
        pwm_value = min(120, max(40, int(abs(horizontal_output) * 1.5)))
        
        if horizontal_output > 0:
            # Person is too far right, turn right to center them
            return f"R{pwm_value}"  # Right with precise PWM
        else:
            # Person is too far left, turn left to center them  
            return f"L{pwm_value}"  # Left with precise PWM
    
    # Distance control (forward/backward) - Secondary priority
    elif abs(distance_output) > 20:  # Increased dead zone for distance (centering is priority)
        if distance_output > 0:
            # Person is too far, move forward
            # Map distance error to PWM value (60-150 range for smooth forward motion)
            pwm_value = min(150, max(60, int(abs(distance_output) * 1.2)))
            return f"F{pwm_value}"  # Forward with precise PWM
        # Note: We don't move backward to avoid being too aggressive
    
    return "S"  # Hold position if well-centered and at good distance

def kinematics_to_pwms(cx: int, frame_width: int, dist_cm: float, close_cm: float, far_cm: float,
                       lin_kp: float, ang_kp: float, pwm_scale: float, pwm_turn_scale: float,
                       wheel_base: float, center_margin: float, close_stop_ratio: float) -> (int, int):
    # Horizontal error (pixels)
    center_x = frame_width // 2
    horiz_err_px = cx - center_x

    # Center band in pixels
    margin_px = int(center_margin * frame_width)

    # Distance categories
    if dist_cm < close_cm * close_stop_ratio:
        return 0, 0  # Safety stop (no reverse)
    elif dist_cm > far_cm:
        dist_state = "Far"
    elif dist_cm < close_cm:
        dist_state = "Close"
    else:
        dist_state = "Idle"

    # If centered, go forward with fixed speeds (no backward)
    if abs(horiz_err_px) <= margin_px:
        if dist_state == "Far":
            return 240, 240  # push forward when far
        else:
            return 200, 200  # center cruise speed

    # Off-center: proportional turning so it moves just enough to re-center
    # Map horizontal error to turn PWM in [60..170]
    err_abs = abs(horiz_err_px)
    # Normalize by half frame width (edge = 1.0)
    norm = min(1.0, err_abs / (frame_width / 2.0))
    turn_pwm = int(60 + norm * (170 - 60))
    if horiz_err_px > 0:
        # Person is to the right -> turn right (match Arduino rightTurn sign)
        return -turn_pwm, turn_pwm
    else:
        # Person is to the left -> turn left
        return turn_pwm, -turn_pwm


def main() -> None:
    args = parse_args()

    # Load model (YOLOv8/YOLOv10 or other supported weights)
    model_path = Path(args.model).expanduser().resolve()
    model_version = "YOLOv12" if "yolov12" in model_path.name.lower() else "YOLO"
    print(f"Loading {model_version} model from {model_path} …")
    model = YOLO(str(model_path))

    # Set device; ultralytics model has .to() but easiest via predict kwargs later
    device = args.device

    # Performance optimizations
    print("Applying performance optimizations...")
    # Use smaller input size for faster inference
    model.overrides['imgsz'] = args.img_size  # Smaller input size (default is 640)
    print(f"Using image size: {args.img_size}x{args.img_size}")
    # Reduce confidence threshold for faster processing
    if args.conf > 0.5:
        print("Warning: High confidence threshold may reduce FPS. Consider using --conf 0.3-0.4")

    # Open video source with custom resolution
    cap = open_capture(args.source, args.camera_width, args.camera_height)
    
    # Open serial connection
    ser = open_serial_connection(args.serial_port, args.baud_rate)

    prev_center = None  # track center of the first detected person to decide idle vs moving
    last_command = None
    command_cooldown = 0
    
    # Initialize PID controllers for precise tracking
    if args.enable_pid:
        pid_horizontal = PIDController(kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd, setpoint=0.0)
        pid_distance = PIDController(kp=args.pid_kp * 0.5, ki=args.pid_ki * 0.3, kd=args.pid_kd * 0.7, setpoint=0.0)
        print(f"🎯 PID Controller initialized: Kp={args.pid_kp}, Ki={args.pid_ki}, Kd={args.pid_kd}")
        print("🎯 PID tracking will automatically center the person and maintain optimal distance")
    else:
        pid_horizontal = None
        pid_distance = None

    
    # Performance optimization variables
    frame_skip = args.frame_skip  # Process every Nth frame to increase FPS
    frame_count = 0
    fps_start_time = time.time()
    fps_counter = 0
    fps = 0  # Initialize fps variable
    
    # Detection persistence for smooth display
    last_detection = None  # Store last detection for smooth display
    detection_persistence = 8  # Increase persistence to reduce blinking
    detection_counter = 0

    # Lightweight temporal tracking to reduce flicker
    tracked_center = None       # (cx, cy) of the tracked person
    tracked_bbox = None         # (x1, y1, x2, y2)
    last_distance_cm = None     # Persist estimated distance
    miss_count = 0              # How many consecutive frames without detection
    max_miss = 10               # Keep showing for N frames when person briefly disappears
    smoothing_alpha = 0.5       # EMA smoothing for center point

    # Search mode removed: when target is lost, robot will stop
    # Re-introduced search routine per request
    last_person_detected = False
    search_active = False
    search_phase = 0  # 0 -> spin right, 1 -> spin left
    search_phase_start = 0.0
    search_phase_duration = 10.0
    search_phases_completed = 0  # stop after two phases (≈6s)
    detection_pause_active = False
    detection_pause_end = 0.0  # pause 2s on new detection

    def compute_iou(box_a, box_b):
        """Compute IoU between two boxes (x1, y1, x2, y2)."""
        if box_a is None or box_b is None:
            return 0.0
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = area_a + area_b - inter_area
        if denom <= 0:
            return 0.0
        return inter_area / denom
    


    try:
        print("Starting main detection loop...")
        consecutive_failures = 0
        max_failures = 5
        
        while True:
            try:
                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    print(f"Frame capture failed ({consecutive_failures}/{max_failures})")
                    if consecutive_failures >= max_failures:
                        print("Too many consecutive frame failures — exiting")
                        break
                    time.sleep(0.1)  # Brief pause before retry
                    continue
                else:
                    consecutive_failures = 0  # Reset on successful frame
            except Exception as e:
                print(f"Error during frame capture: {e}")
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    print("Too many capture errors — exiting")
                    break
                continue

            frame_count += 1
            
            # Frame skipping for performance
            if frame_count % frame_skip != 0:
                # Draw zone markers on skipped frames too
                frame_height, frame_width = frame.shape[:2]
                center_start = int(frame_width * (0.5 - args.center_margin))
                center_end = int(frame_width * (0.5 + args.center_margin))
                
                # Draw vertical lines for zone boundaries
                cv2.line(frame, (center_start, 0), (center_start, frame_height), (255, 255, 0), 2)  # Yellow
                cv2.line(frame, (center_end, 0), (center_end, frame_height), (255, 255, 0), 2)     # Yellow
                
                # Add zone labels
                cv2.putText(frame, "LEFT (33-100%)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, "CENTER (0-33%)", (center_start + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, "RIGHT (33-100%)", (center_end + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Show last detection for smooth display
                if last_detection and detection_counter < detection_persistence:
                    x1, y1, x2, y2, label = last_detection
                    # Draw rectangle with slightly different color for persistence
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)  # Darker green
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), (0, 200, 0), -1)
                    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                    detection_counter += 1
                
                # Add FPS display
                cv2.putText(frame, f"FPS: {fps:.1f}", (frame_width - 120, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                # Distance dashboard (if available)
                if last_distance_cm is not None and last_distance_cm != float('inf'):
                    cv2.putText(frame, f"Distance: {last_distance_cm:.0f} cm", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Distance: -- cm", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Display the frame
                cv2.imshow("Human Detection (press 'q' to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            # Inference
            try:
                results = model.predict(frame, conf=args.conf, device=device, verbose=False, iou=0.5)
            except Exception as e:
                print(f"Model predict error: {e}")
                time.sleep(0.05)
                continue
            r = results[0]

            person_detected = False
            motor_command = "S"  # Default to stop

            # Find the best person detection based on priority
            best_person = None
            best_score = 0
            best_distance_to_center = float('inf')
            best_size = 0
            
            for box, cls_id, score in zip(
                r.boxes.xyxy.cpu().numpy(),
                r.boxes.cls.cpu().numpy(),
                r.boxes.conf.cpu().numpy(),
            ):
                if int(cls_id) != 0:
                    continue  # not a person

                # Calculate various metrics
                x1, y1, x2, y2 = box.astype(int)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                frame_h, frame_w = frame.shape[:2]
                center_x, center_y = frame_w // 2, frame_h // 2
                distance_to_center = math.hypot(cx - center_x, cy - center_y)
                person_size = (x2 - x1) * (y2 - y1)  # Area of bounding box
                
                # Select best person based on priority
                is_better = False
                if args.person_priority == "confidence":
                    is_better = score > best_score
                elif args.person_priority == "center":
                    is_better = distance_to_center < best_distance_to_center
                elif args.person_priority == "size":
                    is_better = person_size > best_size
                
                if is_better:
                    best_score = score
                    best_distance_to_center = distance_to_center
                    best_size = person_size
                    best_person = (box, score, cx, cy)
            
            # Process only the best person detection
            if best_person is not None:
                box, score, cx, cy = best_person
                person_detected = True
                x1, y1, x2, y2 = box.astype(int)
                height_px = y2 - y1

                # Center point of bbox
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Estimate distance in cm: D = (H_real * f) / h_px
                if height_px > 0:
                    distance_cm = (args.avg_height_cm * args.focal_px) / height_px
                else:
                    distance_cm = float('inf')
                # Persist distance for dashboard
                last_distance_cm = distance_cm

                # Distance category
                if distance_cm < args.close_cm:
                    dist_state = "Close"
                elif distance_cm > args.far_cm:
                    dist_state = "Far"
                else:
                    dist_state = "Idle"  # within band
                


                # Horizontal position with percentage-based indicators
                frame_h, frame_w = frame.shape[:2]
                margin = args.center_margin * frame_w
                
                # Calculate percentage from center (0% = center, 100% = edge)
                center_x = frame_w / 2
                max_offset = frame_w / 2  # Distance from center to edge
                offset_from_center = abs(cx - center_x)
                percentage_from_center = min(100, (offset_from_center / max_offset) * 100)
                
                # Determine position and intensity
                if cx < center_x - margin:
                    # Left side
                    if percentage_from_center < 33:
                        horiz_state = "Slightly Left"
                    elif percentage_from_center < 60:
                        horiz_state = "Left"
                    elif percentage_from_center < 85:
                        horiz_state = "Very Left"
                    else:
                        horiz_state = "Full Left"
                elif cx > center_x + margin:
                    # Right side
                    if percentage_from_center < 33:
                        horiz_state = "Slightly Right"
                    elif percentage_from_center < 60:
                        horiz_state = "Right"
                    elif percentage_from_center < 85:
                        horiz_state = "Very Right"
                    else:
                        horiz_state = "Full Right"
                else:
                    # Center
                    horiz_state = "Center"

                # Movement (idle) check for the first detected person only
                motion_state = "Moving"
                if prev_center is not None:
                    dx = cx - prev_center[0]
                    dy = cy - prev_center[1]
                    dist_moved = math.hypot(dx, dy)
                    if dist_moved < args.idle_thresh:
                        motion_state = "Idle"
                prev_center = (cx, cy)
                



                # Determine motor command automatically when person is detected
                if args.enable_pid and pid_horizontal and pid_distance:
                    # Use PID controller for precise tracking
                    motor_command = determine_motor_command_pid(
                        pid_horizontal, pid_distance, cx, cy, 
                        frame_w, frame_h, distance_cm, args.close_cm, args.far_cm
                    )
                else:
                    # Use simple command logic
                    motor_command = determine_motor_command_simple(horiz_state, dist_state, motion_state)

                # Global safety: stop if inside 80% of the Close threshold (or user-defined ratio)
                if distance_cm < args.close_cm * args.close_stop_ratio:
                    motor_command = "S"

                # Add priority info to label
                priority_info = f"PRIORITY:{args.person_priority.upper()}"
                if args.person_priority == "confidence":
                    priority_info += f"({best_score:.2f})"
                elif args.person_priority == "center":
                    priority_info += f"({best_distance_to_center:.0f}px)"
                elif args.person_priority == "size":
                    priority_info += f"({best_size}px²)"
                
                label = f"{horiz_state} ({percentage_from_center:.0f}%) | {dist_state} {distance_cm:.0f}cm | {motion_state} | CMD:{motor_command} | {priority_info}"

                # Draw rectangle and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # Store detection for persistence
                last_detection = (x1, y1, x2, y2, label)
                detection_counter = 0

            # Send motor command without search: stop before starting a turn (one-shot), move with 140 turn speed
            if person_detected:
                # Enable sonar on detection session
                if not last_person_detected:
                    send_motor_command(ser, "SONAR_ON")
                last_person_detected = True
                if args.use_kinematics:
                    # Stop briefly only when crossing from centered to off-center
                    center_x_tmp = frame_width // 2
                    margin_px_tmp = int(args.center_margin * frame_width)
                    off_center_now = abs(cx - center_x_tmp) > margin_px_tmp
                    if off_center_now and last_command != "TURNING":
                        send_motor_command(ser, "S")
                        last_command = "TURNING"
                    if not off_center_now:
                        last_command = None
                    l_pwm, r_pwm = kinematics_to_pwms(
                        cx, frame_w, distance_cm, args.close_cm, args.far_cm,
                        args.lin_kp, args.ang_kp, args.pwm_scale, args.pwm_turn_scale,
                        args.wheel_base, args.center_margin, args.close_stop_ratio
                    )
                    send_wheel_pwms(ser, l_pwm, r_pwm)
                else:
                    send_motor_command(ser, motor_command)
            else:
                if last_person_detected:
                    send_motor_command(ser, "SONAR_OFF")
                last_person_detected = False
                send_motor_command(ser, "S")
                last_detection = None
                detection_counter = 0

            # Minimal display for maximum FPS
            frame_height, frame_width = frame.shape[:2]
            
            # Only draw center band (wider, less flicker)
            center_x = frame_width // 2
            band_half = int(args.center_margin * frame_width)
            cv2.rectangle(frame, (center_x - band_half, 0), (center_x + band_half, frame_height), (0, 80, 0), 1)
            
            # Update text only every 10 frames to save processing power
            if frame_count % 10 == 0:
                status_text = f"Following: {'ON' if person_detected else 'OFF'}"
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                # Distance dashboard (regular path)
                if last_distance_cm is not None and last_distance_cm != float('inf'):
                    cv2.putText(frame, f"Distance: {last_distance_cm:.0f} cm", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Distance: -- cm", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Minimal status display (removed duplicate and heavy text rendering)
            
            # Lightweight FPS calculation (less frequent updates)
            fps_counter += 1
            if fps_counter % 90 == 0:  # Update FPS less frequently to reduce overhead
                current_time = time.time()
                elapsed_time = current_time - fps_start_time
                fps = fps_counter / elapsed_time if elapsed_time > 0 else 0
                fps_start_time = current_time
                fps_counter = 0
                
                # Only show FPS occasionally to save rendering time
                cv2.putText(frame, f"FPS: {fps:.0f}", (frame_width - 80, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            

            
            # Display the frame
            cv2.imshow("Human Detection (press 'q' to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Stop motors before exiting
        if ser:
            send_motor_command(ser, "S")
            ser.close()
        

        
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
