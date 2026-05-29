#!/usr/bin/env python3
"""
Face Track Node
Camera → MediaPipe face detection → velocity commands → robot follows face
"""
import cv2
import rospy
import numpy as np
import mediapipe as mp
from sensor_msgs.msg import Image
from puppy_control.msg import Velocity
# ── Config ───────────────────────────────────────────────────────────────────
IMG_W = 640
IMG_H = 480
CENTER_X = IMG_W / 2
CENTER_Y = IMG_H / 2
DEADBAND_X = 30        # px — ignore small errors
DEADBAND_Y = 30
TARGET_AREA = 25000    # px² — desired face size (stop when this close)
AREA_DEADBAND = 5000
WALK_VEL = 12          # velocity x for forward
TURN_GAIN = 0.004      # yaw_rate per pixel of error
WALK_GAIN = 0.00005    # velocity adjust per area error
mp_face = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.6)
class FaceTracker:
    def __init__(self):
        rospy.init_node("face_track")
        self.vel_pub = rospy.Publisher("/puppy_control/velocity/autogait", Velocity, queue_size=1)
        rospy.Subscriber("/usb_cam/image_raw", Image, self.on_image)
        # State
        self.tracking = False
        self.face_center = None
        self.face_area = 0
        rospy.loginfo("FaceTrack ready — following faces")
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            self.control_loop()
            rate.sleep()
    def on_image(self, msg):
        img = np.ndarray(shape=(msg.height, msg.width, 3), dtype=np.uint8, buffer=msg.data)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = mp_face.process(rgb)
        self.tracking = False
        if results.detections:
            det = results.detections[0]  # biggest face
            bbox = det.location_data.relative_bounding_box
            x = int(bbox.xmin * IMG_W)
            y = int(bbox.ymin * IMG_H)
            w = int(bbox.width * IMG_W)
            h = int(bbox.height * IMG_H)
            self.face_center = (x + w // 2, y + h // 2)
            self.face_area = w * h
            self.tracking = True
    def control_loop(self):
        if not self.tracking or self.face_center is None:
            self.vel_pub.publish(Velocity(x=0, y=0, yaw_rate=0))
            return
        cx, cy = self.face_center
        err_x = cx - CENTER_X
        err_y = cy - CENTER_Y
        area_err = self.face_area - TARGET_AREA
        yaw = 0.0
        walk = 0.0
        # Horizontal: turn toward face
        if abs(err_x) > DEADBAND_X:
            yaw = err_x * TURN_GAIN
            yaw = max(-0.5, min(0.5, yaw))
        # Vertical / size: walk toward or away
        if abs(area_err) > AREA_DEADBAND:
            walk = area_err * WALK_GAIN
            walk = max(-WALK_VEL, min(WALK_VEL, walk))
        self.vel_pub.publish(Velocity(x=walk, y=0, yaw_rate=yaw))
        # Debug
        rospy.loginfo_throttle(1, f"Face at ({cx},{cy}) area={self.face_area} → yaw={yaw:.2f} walk={walk:.1f}")
if __name__ == "__main__":
    try:
        FaceTracker()
    except rospy.ROSInterruptException:
        pass
