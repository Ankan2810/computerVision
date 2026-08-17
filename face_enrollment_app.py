from detector_3d import Detector_3d
import cv2
import numpy as np
import pickle

class FaceEnrollmentApp:
    def __init__(self):
        self.detector = Detector_3d()
        self.cap = cv2.VideoCapture(0)
        self.face_mesh = self.detector.detector.face_mesh
        self.current_stage = 0
        self.frame_count = 0
        self.required_frames = 15
        self.embeddings_list = []

        # One-time calibration: capture the pose offset the FIRST time we
        # see a reasonably steady face, and subtract it from every reading
        # afterward. This compensates for the camera not being physically
        # aligned with where the user naturally looks (e.g. laptop webcam
        # vs. where the screen/monitor actually is).
        self.calibration_offset = None  # (pitch0, yaw0, roll0) once set
        self.calibration_samples = []
        self.calibration_frames_needed = 20

        # Throttle console prints - printing every frame at ~30fps floods
        # the terminal and can visibly slow things down, especially in
        # VSCode's integrated terminal.
        self._print_counter = 0
        self._print_every_n = 10

        
    def run(self):
        while True:
            ret, img = self.cap.read()
            
            height = img.shape[0]
            width = img.shape[1]
            
            if not ret:
                break
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_rgb.flags.writeable = False
            
            res = self.face_mesh.process(img_rgb)
            
            img_rgb.flags.writeable = True
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            
            if res.multi_face_landmarks: 
                for face_landmarks in res.multi_face_landmarks:
                    landmark_list = face_landmarks.landmark

                    pitch, yaw, roll = self.detector.estimate_pose(landmark_list, width, height)

                    if pitch is None:
                        print("failed, skipping")
                        break

                    # --- Calibration: learn the user's natural "neutral"
                    # pose during the first ~20 valid frames, then apply it
                    # as an offset to every subsequent reading. ---
                    if self.calibration_offset is None:
                        self.calibration_samples.append((pitch, yaw, roll))
                        if len(self.calibration_samples) >= self.calibration_frames_needed:
                            arr = np.array(self.calibration_samples)
                            self.calibration_offset = tuple(np.median(arr, axis=0))
                            print(f"Calibration done. Offset (pitch,yaw,roll) = {self.calibration_offset}")
                        else:
                            print(f"Calibrating... ({len(self.calibration_samples)}/{self.calibration_frames_needed}) Hold a natural, comfortable pose")
                        continue

                    pitch -= self.calibration_offset[0]
                    yaw -= self.calibration_offset[1]
                    roll -= self.calibration_offset[2]

                    is_valid, message = self.detector.check_enrollment_status(pitch, yaw, roll, self.current_stage)
                    self._print_counter += 1
                    if self._print_counter % self._print_every_n == 0:
                        print(f"{message}  (Pitch: {pitch:.2f} | Yaw: {yaw:.2f} | Roll: {roll:.2f})")
                    
                    if is_valid:
                        rgb_face = self.detector.color_space_conversion(img, landmark_list, width, height)
                        embedding = self.detector.get_embedding(rgb_face)
                        if embedding is None:
                            print("InsightFace cannot detect face in this cropped frame, skip")
                            break
                        self.embeddings_list.append(embedding)
                        self.frame_count += 1
                        break
                    
            if self.frame_count == self.required_frames:
                self.current_stage += 1
                self.frame_count = 0
                
            if self.current_stage > 3:
                break
            
            cv2.imshow("face enrollment app", img_bgr)
            if cv2.waitKey(1) == ord('q') or cv2.getWindowProperty("face enrollment app", cv2.WND_PROP_VISIBLE) < 1:
                break
            
        self.cap.release()
        cv2.destroyAllWindows()
        self.save_data("ankan.pkl")
        
    def save_data(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.embeddings_list, f)
       
if __name__ == "__main__":
    app = FaceEnrollmentApp()
    app.run()