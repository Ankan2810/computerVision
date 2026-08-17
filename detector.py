import cv2 as cv
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import mediapipe as mp
import math
import numpy as np

class Detector:
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.mp_face_mesh = mp.solutions.face_mesh
        
        self.mp_hands = mp.solutions.hands
        
        self.mp_pose = mp.solutions.pose
        self.pose_img = self.mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, model_complexity=1)
        self.pose_video = self.mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, 
                          min_tracking_confidence=0.5, model_complexity=1)
        
        
        # NOTE: 159/386 are UPPER EYELID landmarks, not eye corners. The 3D
        # model points in Detector_3d (225,-170,135 etc.) are the classic
        # dlib/OpenCV head-pose anthropometric template, which is calibrated
        # against eye OUTER CORNERS and mouth corners. Feeding it eyelid
        # points instead introduces a real geometric mismatch -> a large,
        # STABLE bias in yaw (not noise), which matches the ~40-45 deg
        # offset seen even when facing the camera directly.
        # 33  = right eye outer corner (subject-relative)
        # 263 = left eye outer corner (subject-relative)
        self.face_id = {"nose_tip": 1, "chin": 152, "left_eye": 263, "right_eye": 33,
                        "left_mouth": 291, "right_mouth": 61}
        self.hand_id = {"wrist": 0, "thumb": 4, "index_finger": 8, "middle_finger": 12,
                        "ring_finger": 16, "little_finger": 20}
        
        self.drawing_spec = self.mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5
        )
        
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5
        )
        
    def get_coordinate(self, landmark_list, target_id, 
                            img_width, img_height):
        if hasattr(landmark_list, 'landmark'):
            pointer = landmark_list.landmark[target_id]
        else:
            pointer = landmark_list[target_id]
        X = int(pointer.x * img_width)
        Y = int(pointer.y * img_height)
        return (X,Y)
    
    def calculate_distance(self, p1, p2):
        d = math.sqrt(((p2[0] - p1[0])*(p2[0] - p1[0])) + ((p2[1]-p1[1])*(p2[1]-p1[1])))
        return d
    
    def get_angle(self, p1, p2, p3):
        angle_p22p1 = math.atan2(p1[1]-p2[1], p1[0]-p2[0])
        angle_p22p3 = math.atan2(p3[1]-p2[1], p3[0]-p2[0])
        
        angle_dif = abs(math.degrees(angle_p22p3-angle_p22p1))
        
        if angle_dif > 180:
            angle_dif = 360 - angle_dif
        
        return angle_dif
    
    def get_finger_state(self, hand_landmarks):
        finger_state = []
        tips_id = [8,12,16,20]
        PIPs_id = [6,10,14,18]
        
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[2].x:
            finger_state.append(1)
        else:
            finger_state.append(0)

        for tip_id, PIP_id in zip(tips_id, PIPs_id):
            if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[PIP_id].y:
                finger_state.append(1)
            else:
                finger_state.append(0)
        
        return finger_state
    
    def pose_detection(self, img):
        return self.pose_video.process(img)
    
    def hand_detection(self, img):
        return self.hands.process(img)
    
    def get_pixels_coordinate(self, landmark_list, img_width, img_height):
        chin = self.get_coordinate(landmark_list, self.face_id["chin"], img_width, img_height)
        l_eye = self.get_coordinate(landmark_list, self.face_id["left_eye"], img_width, img_height)
        r_eye = self.get_coordinate(landmark_list, self.face_id["right_eye"], img_width, img_height)
        nose_tip = self.get_coordinate(landmark_list, self.face_id["nose_tip"], img_width, img_height)
        l_mouth = self.get_coordinate(landmark_list, self.face_id["left_mouth"], img_width, img_height)
        r_mouth = self.get_coordinate(landmark_list, self.face_id["right_mouth"], img_width, img_height)
        
        pixel_list = []
        
        pixel_list.append(nose_tip)
        pixel_list.append(chin)
        pixel_list.append(l_eye)
        pixel_list.append(r_eye)
        pixel_list.append(l_mouth)
        pixel_list.append(r_mouth)
        
        res = np.array(pixel_list, np.float64)
        
        return res
    
    def get_bounding_box(self, landmark_list, img_width, img_height):
        x_list = []
        y_list = []
        for landmark in landmark_list:
            X = int(landmark.x * img_width)
            Y = int(landmark.y * img_height)
        
            x_list.append(X)
            y_list.append(Y)
        
        return max(0, min(y_list)), min(img_height, max(y_list)), max(0, min(x_list)), min(img_width, max(x_list))