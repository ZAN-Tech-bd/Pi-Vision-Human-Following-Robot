# 🤖 Pi Vision Human Following Robot

A real-time human detection and following robot system using YOLO and OpenCV for person detection and tracking. This robot is designed to intelligently follow a person, adjusting its speed and direction based on the person's position and distance.

-----

## 🚀 Features

  * **Real-time Human Detection**: Utilizes YOLO (YOLOv8/YOLOv10) for accurate and efficient person detection.
  * **Smart Following**: The robot follows a person based on their position and distance from the camera.
  * **Percentage-based Positioning**: Displays detailed left/right position with percentages for precise tracking.
  * **Distance-based Speed Control**: Adjusts its speed based on the distance to the person it's following.
  * **Arduino Motor Control**: Communicates with an Arduino via serial to control the L298N motor driver.

-----

## 📋 Requirements

### Hardware

  * Python 3.8+ (tested with Python 3.13)
  * Webcam
  * Arduino with L298N motor driver
  * YOLO model file (`yolov8n.pt` or `yolov10n.pt`)
  * Sonar Sensor (HC-SR04)

### Software

  * **ultralytics** (\>=8.3.0)
  * **opencv-python** (\>=4.7.0)
  * **torch** (\>=2.0.0)
  * **torchvision** (\>=0.15.0)
  * **pyserial** (\>=3.5)

-----

## 🛠️ Installation & Setup

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/zan-tech-bd/pi-vision-human-following-robot.git
    cd pi-vision-human-following-robot/Weight_lifting_Robot
    ```

2.  **Create a Python virtual environment:**

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Python dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Download YOLO model:**
    The system will automatically download `yolov8n.pt` if it's not found in the project directory.

5.  **Upload Arduino code:**

      * Open `arduino_motor_control.ino` in the Arduino IDE.
      * Connect your Arduino board to your computer and upload the sketch.

-----

## 🔧 Hardware Setup & Circuit

### Arduino Pin Connections (L298N):

  * **ENA** → Pin 3 (PWM)
  * **IN1** → Pin 4
  * **IN2** → Pin 5
  * **IN3** → Pin 7
  * **IN4** → Pin 6
  * **ENB** → Pin 9 (PWM)

### Motor Connections:

  * **Motor A**: Left motor
  * **Motor B**: Right motor

### Sonar Sensor (HC-SR04) Connections:

  * **TRIG\_PIN\_A** -\> Pin 12
  * **ECHO\_PIN\_A** -\> Pin 13
  * **TRIG\_PIN\_B** -\> Pin 10
  * **ECHO\_PIN\_B** -\> Pin 11

-----

## 🎮 Usage

### Basic Usage

To run the robot with default settings, use the following command:

```bash
python main.py
```

### Advanced Usage

You can customize the robot's behavior with the following command-line options:

```bash
python main.py --source 0 --model yolov8n.pt --conf 0.45 --serial_port /dev/ttyUSB0
```

### Command-Line Options

  * `--source`: Camera index or video file (default: 0).
  * `--model`: Path to the YOLO model file (default: `yolov8n.pt`).
  * `--conf`: Confidence threshold for object detection (default: 0.45).
  * `--img_size`: Input image size (default: 224).
  * `--frame_skip`: Process every Nth frame to improve performance (default: 2).
  * `--camera_width`: Camera capture width (default: 640).
  * `--camera_height`: Camera capture height (default: 480).
  * `--single_person`: Track only one person (the one with the best detection).
  * `--person_priority`: Priority for selecting which person to track ('confidence', 'center', or 'size') (default: 'center').
  * `--center_margin`: The fraction of the frame's width that is treated as the center (default: 0.28).
  * `--close_cm`: The distance (in cm) at which the robot considers a person "close" (default: 320).
  * `--close_stop_ratio`: The robot will stop when the distance is less than `close_cm` multiplied by this ratio (default: 1.0).
  * `--serial_port`: The serial port for Arduino communication (e.g., `/dev/ttyUSB0`).
  * `--baud_rate`: The baud rate for serial communication (default: 9600).
  * `--device`: The device to run the model on ('cpu' or 'cuda').
  * `--use_kinematics`: Use kinematics to compute left/right PWMs.

-----

## 🎯 Motor Control Logic

### Speed Control

  * **Idle Distance**: The robot moves at a moderate speed.
  * **Far Distance**: The robot moves at a faster speed to catch up.
  * **Close Distance**: The robot stops as a safety precaution.

### Movement Commands

  * **Center + Far**: Move forward.
  * **Center + Idle**: Move forward.
  * **Left positions**: Turn right to re-center the person.
  * **Right positions**: Turn left to re-center the person.
  * **Close distance**: Stop all movement.

-----

## 🧪 Testing

### Test the Camera

To make sure your camera is working correctly, you can run the `test_camera.py` script:

```bash
python test_camera.py
```

This will test camera indices 0-5 and tell you which ones are working.

-----

## 🔧 Troubleshooting

### Common Issues

1.  **Camera not working**:

      * Check if the camera is properly connected.
      * Make sure you have the correct camera index (try `--source 1`, `--source 2`, etc.).
      * Close any other applications that might be using the camera.

2.  **Serial connection failed**:

      * Ensure the Arduino is connected to your computer.
      * Verify you are using the correct COM port (`--serial_port`).
      * Make sure the Arduino code has been successfully uploaded.

3.  **Robot not following properly**:

      * Check the motor connections to the L298N driver.
      * Verify the Arduino code is uploaded and running.
      * Adjust the distance thresholds (`--close_cm`, `--far_cm`) for your environment.

-----

## 📁 File Structure

```
Weight_lifting_Robot/
├── main.py                    # Main application script
├── arduino_motor_control.ino  # Arduino motor control code
├── requirements.txt           # Python dependencies
├── run_robot.sh               # Bash script to run the robot
├── test_camera.py             # Camera testing script
├── README.md                  # This file
└── yolov8n.pt                 # YOLO model (auto-downloaded)
```
