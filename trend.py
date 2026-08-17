from detector import Detector
import cv2
import random

class trending_app:
    
    def __init__(self):
        self.detector = Detector()
        self.hands = self.detector.mp_hands.Hands(max_num_hands = 2)
        self.cap = cv2.VideoCapture(0)
        self.effect_index = 0
        self.left_locked = False
        self.right_locked = False
        self.color_bag = list(range(22))
        random.shuffle(self.color_bag)
        self.current_colormap = self.color_bag.pop()
        
    def draw_bounding_box(self, frame, landmark_list, img_width, img_height):
        roi = None
        
        min_y, max_y, min_x, max_x = self.detector.get_bounding_box(landmark_list, img_width, img_height)
        
        if min_y < max_y and min_x < max_x:
            roi = frame[min_y:max_y, min_x:max_x]
            
        return roi, min_y, max_y, min_x, max_x
    
    def get_finger_state(self, landmark_list, img_width, img_height):
        x1, y1 = self.detector.get_coordinate(landmark_list, 4, img_width, img_height)
        x2, y2 = self.detector.get_coordinate(landmark_list, 8, img_width, img_height)
        
        distance = self.detector.calculate_distance((x1, y1), (x2, y2))
        
        if distance < 10:
            return True
        
        return False
        
        
        
    def run(self):
        while True:
            ret, img = self.cap.read()
            
            img = cv2.flip(img, 1)
            
            if not ret:
                break
            
            height, width = img.shape[:2]
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            res = self.hands.process(img_rgb)
            
            hands_list = []
            if res.multi_hand_landmarks:
                
                if len(res.multi_hand_landmarks) == 2:
                    first = res.multi_hand_landmarks[0].landmark[0].x
                    second = res.multi_hand_landmarks[1].landmark[0].x
                    
                    left_hand = None
                    right_hand = None
                    
                    if first < second:
                        left_hand = res.multi_hand_landmarks[0].landmark
                        right_hand = res.multi_hand_landmarks[1].landmark
                    else:
                        left_hand = res.multi_hand_landmarks[1].landmark
                        right_hand = res.multi_hand_landmarks[0].landmark
                        
                    left_folded = self.get_finger_state(left_hand, width, height)
                    right_folded = self.get_finger_state(right_hand, width, height)
                    
                    hands_list.append(left_hand[4])
                    hands_list.append(left_hand[8])
                    hands_list.append(right_hand[4])
                    hands_list.append(right_hand[8])
                    
                    if left_folded and not self.left_locked:
                        self.effect_index = (self.effect_index + 1) % 4
                        self.left_locked = True
                        
                    elif not left_folded:
                        self.left_locked = False
                    if right_folded and not self.right_locked:
                        if self.effect_index == 1:
                            if len(self.color_bag) == 0:
                                self.color_bag = list(range(22))
                                random.shuffle(self.color_bag)
                            self.current_colormap = self.color_bag.pop()
                        self.right_locked = True
                    elif not right_folded:
                        self.right_locked = False                        
                    roi, min_y, max_y, min_x, max_x= self.draw_bounding_box(img, hands_list, width, height)                    
                    if self.effect_index == 1:
                        if roi is not None:
                            colored_roi = cv2.applyColorMap(roi,  self.current_colormap)
                            img[min_y:max_y, min_x:max_x] = colored_roi
                            
                    elif self.effect_index == 2:
                        if roi is not None:
                            bit_wised_roi = cv2.bitwise_not(roi)
                            img[min_y:max_y, min_x:max_x] = bit_wised_roi
                    elif self.effect_index == 3:
                        if roi is not None:
                            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                            bgr_roi = cv2.cvtColor(gray_roi, cv2.COLOR_GRAY2BGR)
                            
                            img[min_y:max_y, min_x:max_x] = bgr_roi
                            
                        
            cv2.imshow("Trending app", img)
            if cv2.waitKey(1) == ord('q') or cv2.getWindowProperty("Trending app", cv2.WND_PROP_VISIBLE) < 1:
                break
                
        self.cap.release()
        cv2.destroyAllWindows()
                        
if __name__ == "__main__":
    
    app = trending_app()
    app.run()