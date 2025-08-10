#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/hana/Desktop/1/Weight_lifting_Robot"
PY="$PROJECT_DIR/venv/bin/python"
INO="$PROJECT_DIR/arduino_motor_control.ino"
PORT="/dev/ttyUSB0"

cd "$PROJECT_DIR"

# Ensure venv exists
if [ ! -x "$PY" ]; then
  echo "Python venv not found. Creating..."
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
else
  source venv/bin/activate
fi

# Environment for GUI
export QT_QPA_PLATFORM=xcb

# Auto-upload Arduino sketch if Arduino CLI available
if command -v arduino-cli >/dev/null 2>&1; then
  echo "Uploading Arduino sketch with arduino-cli..."
  # Try to guess FQBN if not configured; fall back to IDE CLI
  if arduino-cli board list | grep -q "$PORT"; then
    FQBN=$(arduino-cli board list | awk "/$PORT/ {print \$NF}" | tail -n1)
    if [ -n "$FQBN" ] && [ "$FQBN" != "" ]; then
      arduino-cli compile -b "$FQBN" "$INO"
      arduino-cli upload -p "$PORT" -b "$FQBN" "$INO" || true
    fi
  fi
fi

# If IDE CLI exists, use it as a fallback to upload
if command -v arduino >/dev/null 2>&1; then
  echo "Uploading Arduino sketch with Arduino IDE CLI..."
  fuser -k "$PORT" 2>/dev/null || true
  /usr/bin/arduino --upload "$INO" --port "$PORT" | cat || true
fi

# Choose a camera source robustly: prefer most stable /dev/video0, else first available, else 'auto'
if [ -e /dev/video0 ]; then
  SOURCE=/dev/video0
else
  CAM_HINT=$(ls -1 /dev/video* 2>/dev/null | head -n1 || true)
  if [ -n "$CAM_HINT" ]; then
    SOURCE="$CAM_HINT"
  else
    SOURCE=auto
  fi
fi

SER_HINT="$PORT"
echo "Starting Human Follower Robot..."
echo "Camera candidate: ${CAM_HINT:-none} | Serial: $SER_HINT"

exec "$PY" main.py \
  --source "$SOURCE" \
  --model yolov8n.pt \
  --conf 0.45 \
  --img_size 224 \
  --frame_skip 2 \
  --camera_width 640 \
  --camera_height 480 \
  --single_person \
  --person_priority center \
  --center_margin 0.28 \
  --close_cm 320 \
  --close_stop_ratio 1.0 \
  --serial_port "$SER_HINT" \
  --baud_rate 9600 \
  --device cpu \
  --use_kinematics
