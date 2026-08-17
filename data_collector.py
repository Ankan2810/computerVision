import cv2
import mediapipe as mp
import csv
import os

class DataCollector:
    def __init__(self, output_file="dataset.csv"):
        self.output_file = output_file
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.init_csv()

    def init_csv(self):
        if not os.path.exists(self.output_file):
            with open(self.output_file, mode='w', newline='') as f:
                writer = csv.writer(f)
                header = ['label']
                # Tạo header cho 42 điểm (2 tay x 21 điểm), mỗi điểm có x, y, z
                for i in range(42):
                    header.extend([f'x{i}', f'y{i}', f'z{i}'])
                writer.writerow(header)

    def extract_features(self, multi_hand_landmarks, multi_handedness):
        # Khởi tạo mảng mặc định cho 42 điểm (chứa giá trị 0.0)
        features = [0.0] * (42 * 3)
        
        for hand_landmarks, handedness in zip(multi_hand_landmarks, multi_handedness):
            label = handedness.classification[0].label
            
            # Tay trái bắt đầu từ index 0, tay phải bắt đầu từ index 21*3 = 63
            start_idx = 0 if label == 'Left' else 63
            
            for i, lm in enumerate(hand_landmarks.landmark):
                idx = start_idx + (i * 3)
                features[idx] = lm.x
                features[idx+1] = lm.y
                features[idx+2] = lm.z
                
        return features

    def run(self):
        cap = cv2.VideoCapture(0)
        
        # Bảng quy đổi phím bấm sang nhãn dữ liệu
        label_map = {
            ord('d'): 'dragon',
            ord('t'): 'tiger',
            ord('b'): 'bird'
        }

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

            cv2.imshow("Data Collector", frame)
            key = cv2.waitKey(1)

            if key == ord('q') or cv2.getWindowProperty("Data Collector", cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key in label_map:
                if results.multi_hand_landmarks and results.multi_handedness:
                    features = self.extract_features(results.multi_hand_landmarks, results.multi_handedness)
                    
                    # Ghi dữ liệu vào file CSV
                    with open(self.output_file, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([label_map[key]] + features)
                    
                    print(f"Recorded 1 sample for: {label_map[key]}")

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = DataCollector()
    collector.run()