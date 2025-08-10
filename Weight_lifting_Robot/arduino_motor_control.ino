/*
 * Advanced L298N Motor Control with PID Centering and Distance Modes
 *
 * Compatible with:
 *  - Simple manual commands: F,B,L,R,S (and diagonals G,I,H,J) for compatibility
 *  - Advanced commands: D<distance_cm>E<error_px> (e.g., D300E-045)
 *  - PID tuning: KPxxx, KIxxx, KDxxx (e.g., KP120 for 1.20)
 *  - Reset PID/state: R
 *
 * Pins (per your wiring): ENA=3, IN1=4, IN2=5, IN3=6, IN4=7, ENB=9
 */

 #include <Arduino.h>

 // Motor pins
 #define ENA 3    // Right motor speed (PWM)
 #define IN1 4    // Right motor direction
 #define IN2 5
 #define IN3 7    // Left motor direction
 #define IN4 6
 #define ENB 9    // Left motor speed (PWM)
 
 // Sonar (HC-SR04) pins
 // Sensor A (existing)
 #define TRIG_PIN_A 12
 #define ECHO_PIN_A 13
 // Sensor B (new)
 #define TRIG_PIN_B 10
 #define ECHO_PIN_B 11
 
 // Distance thresholds (cm)
 const int CLOSE_DISTANCE = 120;
 const int IDLE_DISTANCE  = 240;
 const int FAR_DISTANCE   = 380;
 
 // Speed settings
 const int STOP_SPEED = 0;
 const int IDLE_SPEED = 140;
 const int FAR_SPEED  = 170;
 const int TURN_BASE  = 140;
 const int MAX_PWM    = 255;
 
 // PID controller
 float kp = 1.2f;
 float ki = 0.0f;
 float kd = 1.8f;
 float pidIntegral = 0.0f;
 float prevError = 0.0f;
 unsigned long lastPidMs = 0;
 
 // State
 int currentDistance = 500;
 int currentErrorPx  = 0;
 bool haveAdvancedInput = false;
 unsigned long lastCommandMs = 0;
 const unsigned long COMMAND_TIMEOUT_MS = 800;
 
 // Sonar safety parameters
 const int OBSTACLE_STOP_CM = 60;                 // Stop/reverse if obstacle is closer than this
 const unsigned long OBSTACLE_REVERSE_MS = 1000;  // Reverse duration when obstacle hit (ms)
 const unsigned long SONAR_SAMPLE_MS = 120;       // Sonar sample cadence
 
 String lineBuf;
 
 // Sonar state
 unsigned long lastSonarMs = 0;
 bool obstacleActive = false;
 unsigned long obstacleEndMs = 0;
 int currentSonarCm = 999;
bool sonarEnabled = false; // Controlled from host (Python)
 
 // Function declarations
 void setMotorSpeeds(int left, int right);
 void stopMotors();
 void parseLine(const String &line);
 void applyAdvancedControl();
 void resetPID();
 long readSonarCm(uint8_t trigPin, uint8_t echoPin);
 long readMinSonarCm();
 
 // Manual control
 void forwardMove();
 void backwardMove();
 void leftTurn();
 void rightTurn();
 void forward_left();
 void forward_right();
 void back_left();
 void back_right();
 
 void setup() {
   Serial.begin(9600);
   pinMode(ENA, OUTPUT);
   pinMode(IN1, OUTPUT);
   pinMode(IN2, OUTPUT);
   pinMode(IN3, OUTPUT);
   pinMode(IN4, OUTPUT);
    pinMode(ENB, OUTPUT);
    // Sonar pins
    pinMode(TRIG_PIN_A, OUTPUT);
    pinMode(ECHO_PIN_A, INPUT);
    pinMode(TRIG_PIN_B, OUTPUT);
    pinMode(ECHO_PIN_B, INPUT);
   stopMotors();
   lastCommandMs = millis();
   lastPidMs = millis();
   Serial.println(F("Advanced Motor Control + PID Ready"));
 }
 
 void loop() {
   while (Serial.available() > 0) {
     char c = (char)Serial.read();
     if (c == '\n' || c == '\r') {
       if (lineBuf.length() > 0) {
         parseLine(lineBuf);
         lineBuf = "";
       }
     } else {
       if (lineBuf.length() < 64) lineBuf += c;
     }
   }
 
    // Periodic sonar sampling (active only when enabled)
    unsigned long nowMs = millis();
    if (sonarEnabled && nowMs - lastSonarMs >= SONAR_SAMPLE_MS && !obstacleActive) {
      lastSonarMs = nowMs;
       long d = readMinSonarCm();
      if (d > 0) currentSonarCm = (int)d;
      if (d > 0 && d <= OBSTACLE_STOP_CM) {
        // Engage obstacle avoidance: stop and reverse in place slowly
        obstacleActive = true;
        obstacleEndMs = nowMs + OBSTACLE_REVERSE_MS;
        setMotorSpeeds(-120, -120);
      }
    }

    // Maintain obstacle reverse window
    if (obstacleActive) {
      if (nowMs >= obstacleEndMs) {
        obstacleActive = false;
        stopMotors();
      } else {
        // Keep reversing gently during the window
        setMotorSpeeds(-120, -120);
      }
      return; // Skip advanced control while obstacle avoidance is active
    }

   if (millis() - lastCommandMs > COMMAND_TIMEOUT_MS) {
     stopMotors();
     haveAdvancedInput = false;
   }
 
   if (haveAdvancedInput) {
     applyAdvancedControl();
   }
 }
 
 // -------------------- Parsing & Control --------------------
 void parseLine(const String &line) {
   lastCommandMs = millis();
 
   String cmd = line;
   cmd.trim();
   cmd.toUpperCase();
 
   if (cmd.startsWith("D")) {
     int ePos = cmd.indexOf('E');
     if (ePos > 1) {
       int dVal = cmd.substring(1, ePos).toInt();
       int eVal = cmd.substring(ePos + 1).toInt();
       currentDistance = constrain(dVal, 10, 500);
       currentErrorPx  = constrain(eVal, -200, 200);
       haveAdvancedInput = true;
       Serial.print(F("[ADV] D=")); Serial.print(currentDistance);
       Serial.print(F(" E=")); Serial.println(currentErrorPx);
       return;
     }
   }
 
   // PID tuning
   if (cmd.startsWith("KP")) { kp = cmd.substring(2).toInt() / 100.0f; Serial.print(F("KP=")); Serial.println(kp, 2); return; }
   if (cmd.startsWith("KI")) { ki = cmd.substring(2).toInt() / 100.0f; Serial.print(F("KI=")); Serial.println(ki, 2); return; }
   if (cmd.startsWith("KD")) { kd = cmd.substring(2).toInt() / 100.0f; Serial.print(F("KD=")); Serial.println(kd, 2); return; }
  if (cmd == "SONAR_ON")  { sonarEnabled = true;  Serial.println(F("SONAR=ON"));  return; }
  if (cmd == "SONAR_OFF") { sonarEnabled = false; Serial.println(F("SONAR=OFF")); return; }
 
   // Manual control (intuitive mappings)
   if (cmd == "F") { forwardMove(); haveAdvancedInput = false; return; }
   if (cmd == "B") { backwardMove(); haveAdvancedInput = false; return; }
   if (cmd == "L") { leftTurn(); haveAdvancedInput = false; return; }
   if (cmd == "R") { rightTurn(); haveAdvancedInput = false; return; }

  // Direct wheel command: M<left>,<right>  e.g., M-120,150
  if (cmd.startsWith("M")) {
    int comma = cmd.indexOf(',');
    if (comma > 1 && comma < (int)cmd.length() - 1) {
      long left = cmd.substring(1, comma).toInt();
      long right = cmd.substring(comma + 1).toInt();
      left = constrain(left, -MAX_PWM, MAX_PWM);
      right = constrain(right, -MAX_PWM, MAX_PWM);
      setMotorSpeeds((int)left, (int)right);
      haveAdvancedInput = false;
      return;
    }
  }
 
   // Diagonal / extra
   if (cmd == "G") { forward_left(); haveAdvancedInput = false; return; }
   if (cmd == "I") { forward_right(); haveAdvancedInput = false; return; }
   if (cmd == "H") { back_left(); haveAdvancedInput = false; return; }
   if (cmd == "J") { back_right(); haveAdvancedInput = false; return; }
 
   if (cmd == "S") { stopMotors(); haveAdvancedInput = false; return; }
   if (cmd == "RESET" || cmd == "P" || cmd == "RP") { resetPID(); return; }
 }
 
 void applyAdvancedControl() {
   int base = STOP_SPEED;
   if (currentDistance < CLOSE_DISTANCE) {
     base = STOP_SPEED;
   } else if (currentDistance > FAR_DISTANCE) {
     base = FAR_SPEED;
   } else {
     base = IDLE_SPEED;
   }
 
   unsigned long now = millis();
   float dt = (now - lastPidMs) / 1000.0f;
   if (dt <= 0.0f) dt = 0.001f;
   lastPidMs = now;
 
   float error = (float)currentErrorPx;
   pidIntegral += error * dt;
   float derivative = (error - prevError) / dt;
   float output = kp * error + ki * pidIntegral + kd * derivative;
   prevError = error;
 
   int turn = (int)constrain(output, -120, 120);
   int left = base;
   int right = base;
 
   if (base == STOP_SPEED) {
     left = TURN_BASE - turn;
     right = TURN_BASE + turn;
   } else {
     left = base - turn;
     right = base + turn;
   }
 
   left  = constrain(left, -MAX_PWM, MAX_PWM);
   right = constrain(right, -MAX_PWM, MAX_PWM);
   setMotorSpeeds(left, right);
 }
 
 void resetPID() {
   pidIntegral = 0.0f;
   prevError = 0.0f;
 }

  // -------------------- Sonar --------------------
  long readSonarCm(uint8_t trigPin, uint8_t echoPin) {
    // Trigger a 10us pulse
    digitalWrite(trigPin, LOW);
    delayMicroseconds(2);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);
    // Measure echo pulse width
    unsigned long duration = pulseIn(echoPin, HIGH, 30000UL); // 30ms timeout (~5m)
    if (duration == 0) return -1; // timeout -> invalid
    long distanceCm = (long)(duration / 58UL); // standard conversion
    return distanceCm;
  }

  long readMinSonarCm() {
    // Read both sensors sequentially and return the minimum valid distance
    long dA = readSonarCm(TRIG_PIN_A, ECHO_PIN_A);
    delayMicroseconds(200);
    long dB = readSonarCm(TRIG_PIN_B, ECHO_PIN_B);
    if (dA <= 0 && dB <= 0) return -1; // both invalid
    if (dA <= 0) return dB;
    if (dB <= 0) return dA;
    return (dA < dB) ? dA : dB;
  }
 
 // -------------------- Motor Control --------------------
 void setMotorSpeeds(int left, int right) {
   // LEFT motor (ENB, IN3, IN4)
   int l = abs(left);
   analogWrite(ENB, l);
   if (left >= 0) {
     digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW);
   } else {
     digitalWrite(IN3, LOW); digitalWrite(IN4, HIGH);
   }
 
   // RIGHT motor (ENA, IN1, IN2)
   int r = abs(right);
   analogWrite(ENA, r);
   if (right >= 0) {
     digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);
   } else {
     digitalWrite(IN1, LOW); digitalWrite(IN2, HIGH);
   }
 }
 
 void stopMotors() {
   setMotorSpeeds(0, 0);
 }
 
 // -------------------- Movement Functions --------------------
 void forwardMove() {
   setMotorSpeeds(150, 150);
 }
 
 void backwardMove() {
   setMotorSpeeds(-150, -150);
 }
 
 void leftTurn() {
    setMotorSpeeds(TURN_BASE, -TURN_BASE);
 }
 
 void rightTurn() {
    setMotorSpeeds(-TURN_BASE, TURN_BASE);
 }
 
 void forward_left() {
   setMotorSpeeds(80, 150);
 }
 
 void forward_right() {
   setMotorSpeeds(150, 80);
 }
 
 void back_left() {
   setMotorSpeeds(-80, -150);
 }
 
 void back_right() {
   setMotorSpeeds(-150, -80);
 }
 