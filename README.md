# ONIX: A Quadruped-Wheeled Robotic Platform for Automated Railway Crack Detection
ONIX is a hybrid legged-wheeled robot that moves along railway track, watches the rail with a camera, detects visible defect candidates with an on-board AI model, and records every finding with an image, a time and a location. Findings appear on a live web dashboard and can be downloaded as a PDF inspection report.

## The problem
Railway track is exposed to wear, stress and weather. Cracks, fractures, corrosion and surface damage have to be found, documented and followed up. Today this relies on walking patrols, visual checks, track recording cars and ultrasonic testing. These methods are important, but a defect is often noted once as an isolated report, and later inspections cannot easily check whether the same spot was reported before or has got worse.

## The idea
ONIX is built to support inspection, not replace it:
1. A **robot** carries a camera along the track.
2. **AI on a Raspberry Pi 5** detects visible defect candidates in real time.
3. A **web dashboard and PDF report** record each finding so it can be reviewed and followed up.

## Original vision vs current prototype

|         |           Original proposal                |                   Current prototype                        |

| Movement| Fully autonomous, station to station       | Manual: joystick or browser buttons                        |
| Location| GPS coordinates for every defect           | Approximate location from the network address (IP lookup)  |
| Reports | Daily station-wise reports for authorities | Downloadable PDF report of the session                     |
| History | Inspection history across visits           | Detections saved to `inspection_log.csv`                   |

## Features
- Live camera feed with AI bounding boxes
- Detection of 7 defect types (see below), with a confidence score for each
- Duplicate filtering: a defect must appear in 3 consecutive frames, and is logged again only after 5 seconds out of view
- Annotated snapshot saved for every detection, stamped with date, time and location
- Web dashboard: detection list, defect-type chart, map, system health (FPS, CPU temperature, CPU load, memory)
- Alert banner and optional sound for new defects
- Downloadable PDF report
- Robot control from a joystick or from browser buttons, with safety stops
- Status lights for camera, Arduino, joystick and AI model

## Defect classes
1. Transverse cracks
2. Longitudinal cracks
3. Rail fractures
4. Corrosion
5. Wheel burns
6. Rail corrugation
7. Battered joints

## System architecture
```
 Camera --> Raspberry Pi 5 --------------------> Web dashboard + PDF report
            (YOLOv8n via NCNN,                    (Flask, HTML/CSS/JS)
             Flask server,
             joystick input)
                 |
                 | USB serial commands
                 v
            Arduino Uno --> PCA9685 --> 8 x MG995 servos (legs)
                        --> L298N   --> 4 x DC geared motors (wheels)
```

The Raspberry Pi does the high-level work (vision, website, joystick). The Arduino does the low-level work (leg kinematics, gait, wheel control).

## Hardware
|                        Part                            |                       Role                           |

| Raspberry Pi 5                                         | AI inference, camera, web server                     |
| Arduino Uno                                            | Motion control                                       |
| USB webcam                                             | Track imaging                                        |
| 8 x MG995 servos + PCA9685 driver                      | Quadruped legs (2 joints per leg: shoulder and knee) |
| 4 x 1:90 geared DC motors, 70 mm wheels + L298N driver | Wheel drive (skid steering)                          |
| Li-ion battery pack + buck converter                   | Power                                                |
| USB joystick / gamepad                                 | Manual control                                       |
| 3D-printed femur and calf links                        | Leg structure (designed in AutoCAD)                  |

**Why a hybrid?** Legs give posture control and adaptability. Wheels give faster and more efficient movement than servo walking.

## Software stack
- **AI:** YOLOv8n, trained on Google Colab, exported to **NCNN** for fast inference on the Pi's CPU
- **Dataset tools:** Roboflow (labelling, augmentation, train/valid/test split)
- **Backend:** Python, Flask, OpenCV, FPDF2, PySerial, Pygame
- **Frontend:** HTML, CSS, JavaScript, Leaflet and OpenStreetMap
- **Robot control:** inverse kinematics, crawl gait, lean compensation, sit/stand state machine

## How it works
1. **Capture:** the camera feeds frames to OpenCV.
2. **Detect:** YOLOv8n (NCNN) finds defect candidates and gives a class, box and confidence.
3. **Filter:** repeated detections are removed with a 3-frame check and a 5-second cooldown.
4. **Record:** class, confidence, time, location and an annotated snapshot are saved.
5. **Display:** the dashboard shows the live feed and all records, and builds the PDF report.
6. **Move:** joystick or browser commands go from the Pi to the Arduino over serial.

## Roadmap
- Collect and label real railway track images
- Real GPS module for per-defect coordinates
- Persistent inspection history: flag defects previously reported at the same location
- Autonomous patrol mode with start and stop markers
- Real battery monitoring
- Alerts to officers (for example, a Telegram bot)
- Compact enclosure, third leg joint and stronger actuators
- Contact sensors such as ultrasonic probes
