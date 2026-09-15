from detector_3d import Detector_3d
import cv2
import pickle

class ImageEnrollmentApp:
    def __init__(self):
        self.detector = Detector_3d()
        self.face_mesh = self.detector.detector.face_mesh
        self.embeddings_list = []
    
    def img_enroll(self, img_input, output):
        if isinstance(img_input, str):
            img_paths = [img_input]
        elif isinstance(img_input, list):
            img_paths = img_input
        else:
            raise TypeError("")
        
        self.embeddings_list = []
        
        for img in img_paths:
            img = cv2.imread(img)
            
            if img is None: 
                continue
            
            height = img.shape[0]
            width = img.shape[1]
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_rgb.flags.writeable = False
            
            res = self.face_mesh.process(img_rgb)
                        
            if res.multi_face_landmarks:
                for face_landmarks in res.multi_face_landmarks:
                    landmark_list = face_landmarks.landmark
                    rgb_face = self.detector.color_space_conversion(img, landmark_list, width, height)
                    embedding = self.detector.get_embedding(rgb_face)
                    if embedding is None:
                        print("InsightFace cannot detect face in this cropped frame, skip")
                        break
                    self.embeddings_list.append(embedding)
                    break
        self.save_data(output)
        
    def save_data(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.embeddings_list, f)
            