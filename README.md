# tracking_Hand — Hand tracking Dexia

Copie des fichiers liés à la **téléopération gestuelle** (webcam → bras robotique Dexia).

Les sources actives du projet restent dans `ws_moveit/` ; ce dossier sert de **archive / rapport PFE** et de vue d’ensemble.

## Fichiers inclus

| Fichier | Rôle |
|---------|------|
| `gripper_hand.py` | Point d’entrée principal (preview, série directe, ROS) |
| `hand_landmarker.task` | Modèle MediaPipe Hand Landmarker (~7 Mo) |
| `moveit_bridge/hand_teleop_gestures.py` | Gestes, mapping paume, UI OpenCV (bleu marine) |
| `moveit_bridge/hand_teleop_node.py` | Nœud ROS 2 + boucle caméra |
| `moveit_bridge/dexia_servo_mapping.py` | Joints URDF ↔ servos Arduino (1–7) |
| `launch/dexia_hand_teleop.launch.py` | Lance caméra + `hand_teleop` + `arduino_bridge` |
| `setup_moveit_bridge_reference.py` | Extrait `setup.py` (entry point `hand_teleop_node`) |
| `config_dexia_calibration_reference.yaml` | Calibration servos (utilisée par le launch) |

## Dépendances externes (non copiées)

- `moveit_bridge/arduino_bridge_node.py` — pont série `/dev/ttyACM0`
- `mon_robot_description/urdf/robot.urdf` — modèle robot
- `hardware/arduino/bras.ino` — firmware PCA9685

## Lancement (depuis le workspace)

```bash
source /opt/ros/humble/setup.bash
cd ~/Desktop/ws_moveit
source install/setup.bash
ros2 launch moveit_bridge dexia_hand_teleop.launch.py serial_port:=/dev/ttyACM0 camera_index:=0
```

## Lancement direct (script principal)

```bash
python3 gripper_hand.py --preview --camera 0          # caméra seule
python3 gripper_hand.py --direct-serial --port /dev/ttyACM0  # sans ROS
```

## Dépendances Python

- `opencv` (python3-opencv)
- `mediapipe>=0.10.9`
- `numpy`, `certifi`
- ROS 2 Humble + `moveit_bridge` (mode intégré)

## Chaîne de données

```
Webcam → OpenCV → MediaPipe (21 landmarks) → gripper_hand / hand_teleop
  → /joint_command + /dexia/command/gripper → arduino_bridge → bras réel
```
