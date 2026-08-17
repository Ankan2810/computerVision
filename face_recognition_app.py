import cv2
from detector_3d import Detector_3d
import pickle
import numpy as np
from scipy.spatial.distance import cosine

class FaceRecognitionApp:
    
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    EAR_THRESHOLD = 0.21
    EAR_CONSEC_FRAMES = 2

    # Tham số cấu hình cho Passive Liveness
    MOTION_BUFFER_SIZE = 20
    MIN_MOTION_DEGREE = 0.5
    MAX_MOTION_DEGREE = 15.0

    def __init__(self, filename):
        self.detector = Detector_3d()
        self.cap = cv2.VideoCapture(0)
        self.face_mesh = self.detector.detector.face_mesh
        self.base_vector = self.optimize_vector(filename)
        self.threshold = 0.68
        
        self.frame_counter = 0
        self.process_every_n_frames = 5
        self.last_text = "Verifying Liveness..."
        self.last_color = (0, 165, 255)
        self.last_distance = float('nan')
        
    def optimize_vector(self, filename):
        with open(filename, "rb") as f:
            raw_embeddings = pickle.load(f)
        return np.mean(raw_embeddings, axis=0)
    
    def verify_face(self, current_vector):
        distance = cosine(self.base_vector, current_vector)
        if distance <= self.threshold:
            return True, distance
        return False, distance


    def run(self):
        while True:
            ret, img = self.cap.read()
            if not ret:
                break
                
            height, width = img.shape[:2]
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_rgb.flags.writeable = False
            res = self.face_mesh.process(img_rgb)
            img_rgb.flags.writeable = True
            
            if res.multi_face_landmarks:
                for face_landmarks in res.multi_face_landmarks:
                    landmark_list = face_landmarks.landmark
                    min_y, max_y, min_x, max_x = self.detector.get_bounding_box(landmark_list, width, height)
                    
                    if self.frame_counter % self.process_every_n_frames == 0:

                        evaluate_liveness = self.detector.evaluate_liveness(img, landmark_list, width, height)
                        if evaluate_liveness < 0.85:
                            self.last_text = "Spoofing Detected!"
                            self.last_color = (0, 0, 255)
                            self.last_distance = float('nan')
                    
                        
                        else:
                        # Tiến hành nhận diện khuôn mặt sau khi Liveness Passed
                            rgb_face = self.detector.color_space_conversion(img, landmark_list, width, height)
                            current_vector = self.detector.get_embedding(rgb_face)
                        
                            if current_vector is None:
                                self.last_color = (0, 165, 255)
                                self.last_text = "No face"
                                self.last_distance = float('nan')
                            else:
                                is_match, distance = self.verify_face(current_vector)
                                if is_match:
                                    self.last_color = (0, 255, 0)
                                    self.last_text = "Match"
                                else:
                                    self.last_color = (0, 0, 255)
                                    self.last_text = "Unknown"
                                    
                                self.last_distance = distance
                
                    cv2.rectangle(img, (min_x, min_y), (max_x, max_y), self.last_color, 2)
                    cv2.putText(img, f"{self.last_text}", (min_x, min_y-10), cv2.FONT_HERSHEY_COMPLEX, 0.7, self.last_color, 2)
            else:
                self.last_text = "Detecting Liveness..."
                self.last_color = (0, 165, 255)
            
            self.frame_counter += 1
            
            cv2.imshow("Face Recognition", img)
            if cv2.waitKey(1) == ord('q') or cv2.getWindowProperty("Face Recognition", cv2.WND_PROP_VISIBLE) < 1:
                break
                
        self.cap.release()
        cv2.destroyAllWindows()
        
if __name__ == "__main__":
    app = FaceRecognitionApp("ankan.pkl")
    app.run()