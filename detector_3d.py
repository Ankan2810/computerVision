import detector
from detector import Detector
import numpy as np
import mediapipe as mp
import cv2
from insightface.app import FaceAnalysis
import math
import onnxruntime

class Detector_3d:
    
    def __init__(self):
        self.detector = Detector()
        self.nose_tip = (0, 0, 0)
        self.chin = (0, 330, 65)         # Z dương
        self.l_eye = (225, -170, 135)    # Z dương
        self.r_eye = (-225, -170, 135)   # Z dương
        self.l_mouth = (150, 150, 125)   # Z dương
        self.r_mouth = (-150, 150, 125)  # Z dương
        self.points = self.get_3d_model_point()
        self.face_app = FaceAnalysis(name='buffalo_l',
                                     allowed_modules=['detection', 'recognition'],
                                     providers=['CPUExecutionProvider'])
        self.face_app.prepare(ctx_id=-1, det_size=(192, 192))
        self.fas_session = onnxruntime.InferenceSession("models/minifasnet_v2.onnx", providers=['CPUExecutionProvider'])
        self.fas_input_name = self.fas_session.get_inputs()[0].name
        
    def get_3d_model_point(self):
        points = []
        
        points.append(self.nose_tip)
        points.append(self.chin)
        points.append(self.l_eye)
        points.append(self.r_eye)
        points.append(self.l_mouth)
        points.append(self.r_mouth)
        
        arr = np.array(points, np.float64)
        
        return arr
    
    def get_pixels_coordinate(self, landmark_list, img_width, img_height):
        chin = self.detector.get_coordinate(landmark_list, self.detector.face_id["chin"], img_width, img_height)
        l_eye = self.detector.get_coordinate(landmark_list, self.detector.face_id["left_eye"], img_width, img_height)
        r_eye = self.detector.get_coordinate(landmark_list, self.detector.face_id["right_eye"], img_width, img_height)
        nose_tip = self.detector.get_coordinate(landmark_list, self.detector.face_id["nose_tip"], img_width, img_height)
        l_mouth = self.detector.get_coordinate(landmark_list, self.detector.face_id["left_mouth"], img_width, img_height)
        r_mouth = self.detector.get_coordinate(landmark_list, self.detector.face_id["right_mouth"], img_width, img_height)
        
        pixel_list = []
        
        pixel_list.append(nose_tip)
        pixel_list.append(chin)
        pixel_list.append(l_eye)
        pixel_list.append(r_eye)
        pixel_list.append(l_mouth)
        pixel_list.append(r_mouth)
        
        res = np.array(pixel_list, dtype=np.float64)
        
        return res
    
    def get_camera_matrix(self, img_width, img_height):
        focal_length = img_width
        center_x = img_width/2
        center_y = img_height/2
        
        matrix = np.array([[focal_length, 0, center_x],
                          [0, focal_length, center_y],
                          [0, 0, 1]], dtype=np.float64)
        
        dist_coeffs = np.zeros((4,1), dtype=np.float64)
        
        return matrix, dist_coeffs
    
    def estimate_pose(self, landmark_list, img_width, img_height):
        pixels_coordinate = self.get_pixels_coordinate(landmark_list, img_width, img_height)
        matrix, dist_coeffs = self.get_camera_matrix(img_width, img_height)
        
        is_valid, rotation_vector, translation_vector = cv2.solvePnP(self.points, pixels_coordinate,
                                                                       matrix, dist_coeffs, flags= cv2.SOLVEPNP_EPNP)
        
        if not is_valid:
            return None,None,None
        rotation_matrix = cv2.Rodrigues(rotation_vector)[0]
        
        pitch, yaw, roll = cv2.RQDecomp3x3(rotation_matrix)[0]
        
        if pitch > 90:
            pitch -= 180
        elif pitch < -90:
            pitch += 180
            
        if roll > 90:
            roll -= 180
        elif roll < -90:
            roll += 180
            
        return pitch, yaw, roll
    
    def check_enrollment_status(self, pitch, yaw, roll, current_stage):
        is_valid = False
        message = ""
        if current_stage == 0:
            if abs(yaw) < 15 and abs(pitch) < 15 and abs(roll) < 15:
                is_valid = True
                message = "Giữ nguyên tư thế. Đang chụp góc chính diện"
            else:
                message = "Vui lòng nhìn thẳng vào camera"
        elif current_stage == 1:
            if yaw < -20 and abs(roll) < 10:
                is_valid = True
                message = "Giữ nguyên tư thế. Đang chụp góc trái..."
            else:
                message = "Từ từ quay đầu sang trái."
        elif current_stage == 2:
            if yaw > 20 and abs(roll) < 10:
                is_valid = True
                message = "Giữ nguyên tư thế. Đang chụp góc phải..."
            else:
                message = "Từ từ quay đầu sang phải."
        elif current_stage == 3:
            # NOTE: in this pitch convention, tilting the head UP drives
            # pitch NEGATIVE, not positive (confirmed from real footage:
            # user visibly looking up while pitch read -25 to -40). The
            # original "pitch > 15" check could never be satisfied while
            # following the on-screen "look up" instruction, so stage 3
            # would hang forever - that was the "lag", not a perf issue.
            if pitch < -15 and abs(roll) < 10:
                is_valid = True
                message = "Giữ nguyên tư thế. Đang chụp góc từ dưới lên trên..."
            else:
                message = "Từ từ ngước mặt lên trên"
        else:
            message = "Hoàn tất"

        # Debug print throttled by caller if needed - removed the
        # per-rejected-frame print here since it was flooding the console
        # at ~30fps and made the VSCode terminal noticeably sluggish.
        return is_valid, message
    
    def get_bounding_box(self, landmark_list, img_width, img_height):
        x_list = []
        y_list = []
        for landmark in landmark_list:
            X = int(landmark.x * img_width)
            Y = int(landmark.y * img_height)
        
            x_list.append(X)
            y_list.append(Y)
        
        return max(0, min(y_list)), min(img_height, max(y_list)), max(0, min(x_list)), min(img_width, max(x_list))
        
    def color_space_conversion(self, frame, landmark_list, img_width, img_height, padding_ratio=0.4):
        # NOTE: MediaPipe's 468 landmarks stop around the eyebrows/jawline -
        # they don't include forehead or hairline. Cropping tightly to just
        # those landmarks removes context InsightFace's own face detector
        # relies on, so it frequently fails to find a face in the crop even
        # though MediaPipe already did. Padding the box generously (40% by
        # default) fixes this. Also: return BGR directly (InsightFace's
        # native expected format) instead of converting to RGB here, since
        # get_embedding no longer double-converts.
        min_y, max_y, min_x, max_x = self.get_bounding_box(landmark_list, img_width, img_height)

        box_w = max_x - min_x
        box_h = max_y - min_y
        pad_x = int(box_w * padding_ratio)
        pad_y = int(box_h * padding_ratio)

        min_y = max(0, min_y - pad_y)
        max_y = min(img_height, max_y + pad_y)
        min_x = max(0, min_x - pad_x)
        max_x = min(img_width, max_x + pad_x)

        return frame[min_y:max_y, min_x:max_x]
    
    def get_embedding(self, face_image_bgr):
        # face_image_bgr must already be BGR (InsightFace's native format).
        # No more implicit RGB->BGR conversion here - that was fragile and
        # only "worked" because color_space_conversion used to hand back RGB.
        faces = self.face_app.get(face_image_bgr)

        if len(faces) > 0:
            # Trả về vector đặc trưng 512 chiều (embedding)
            return faces[0].embedding
        else:
            return None
    
    def euclidean_distance(self, p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
    
    def calculate_ear(self, eye_landmarks):
        vertical_1 = self.euclidean_distance(eye_landmarks[1], eye_landmarks[5])
        vertical_2 = self.euclidean_distance(eye_landmarks[2], eye_landmarks[4])
        
        horizontal = self.euclidean_distance(eye_landmarks[0], eye_landmarks[3])
        
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        
        return ear
    
    def evaluate_liveness(self, frame, landmark_list, img_width, img_height, padding_ratio=0.8):
        color_conversion = self.color_space_conversion(frame, landmark_list, img_width, img_height, padding_ratio)
        cut_frame = cv2.resize(color_conversion, (80,80))
        frame_float32 = cut_frame.astype(np.float32)
        frame_transposed = np.transpose(frame_float32, (2,0,1))
        matrix = np.expand_dims(frame_transposed, axis=0)
        res = self.fas_session.run(None, {self.fas_input_name: matrix})
        return res[0][0][1]
        
        