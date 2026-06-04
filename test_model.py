from ultralytics import YOLO
import cv2, numpy as np
from sort.sort import Sort
import os


class VehicleDetector:
    
    def __init__(self, model_path, 
                 line_pos=0.80, 
                 line_a_pos=0.70, 
                 band=80, 
                 leave_band=120,
                 conf_thres=0.2, 
                 pixel_to_meter=0.05, 
                 line_distance_m=10.0,
                 frame_history=10, 
                 min_dist_pixels=2,
                 tracker_max_age=60, 
                 tracker_min_hits=1, 
                 tracker_iou=0.2,
                 speed_filter_window=5):
        
        self.model = YOLO(model_path)
        self.tracker = Sort(max_age=tracker_max_age, min_hits=tracker_min_hits, iou_threshold=tracker_iou)
        
        self.LINE_POS = line_pos
        self.LINE_A_POS = line_a_pos
        self.LINE_B_POS = self.LINE_POS
        self.BAND = band
        self.LEAVE_BAND = leave_band
        self.CONF_THRES = conf_thres
        self.CLASSES = {2, 3, 5, 7}
        self.PIXEL_TO_METER = pixel_to_meter
        self.LINE_DISTANCE_M = line_distance_m
        self.FRAME_HISTORY = frame_history
        self.MIN_DIST_PIXELS = min_dist_pixels
        self.SPEED_FILTER_WINDOW = speed_filter_window
        
        self.state = {}
        self.positions_history = {}
        self.counted_vehicles = {}
        self.vehicle_count = 0
        
        self.perspective_matrix = None
        self.perspective_matrix_inv = None
        self.roi_points = None
        self.speed_history = {} 

    
    def setup_perspective_roi(self, frame_shape, roi_points=None):
        h, w = frame_shape[:2]
        if roi_points is None:
            roi_points = np.float32([
                [w * 0.1, h * 0.5],   
                [w * 0.9, h * 0.5],   
                [w, h],               
                [0, h]                 
            ])
        
        # Mặt phẳng đích: hình chữ nhật chuẩn 2D
        dst_points = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])
        
        self.perspective_matrix = cv2.getPerspectiveTransform(roi_points, dst_points)
        self.perspective_matrix_inv = cv2.getPerspectiveTransform(dst_points, roi_points)
        self.roi_points = roi_points

    def transform_point_perspective(self, point, forward=True):
        
        if self.perspective_matrix is None:
            return point
        
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        matrix = self.perspective_matrix if forward else self.perspective_matrix_inv
        transformed = cv2.perspectiveTransform(pt, matrix)
        return tuple(map(float, transformed[0][0]))

    def add_speed_to_history(self, tid, speed_kmh):
        if tid not in self.speed_history:
            self.speed_history[tid] = []
        
        self.speed_history[tid].append(speed_kmh)
        
        if len(self.speed_history[tid]) > self.SPEED_FILTER_WINDOW:
            self.speed_history[tid].pop(0)
        
        avg_speed = sum(self.speed_history[tid]) / len(self.speed_history[tid])
        return avg_speed

    def draw_roi_on_frame(self, frame, color=(0, 255, 0), thickness=2):
        """Vẽ ROI đa giác lên frame"""
        if self.roi_points is not None:
            pts = np.int32(self.roi_points)
            cv2.polylines(frame, [pts], True, color, thickness)

    def side_of_line(self, y, line_y):
        return "A" if y < line_y else "B"

    def calc_pixel_distance(self, p1, p2):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return np.sqrt(dx*dx + dy*dy)

    def compute_speed_m_s(self, history, fps):
       
        if len(history) < 2:
            return 0.0
        x0, y0, f0 = history[0]
        x1, y1, f1 = history[-1]
        dt_frames = f1 - f0
        if dt_frames <= 0:
            return 0.0
        
        if self.perspective_matrix is not None:
            p0_transformed = self.transform_point_perspective((x0, y0), forward=True)
            p1_transformed = self.transform_point_perspective((x1, y1), forward=True)
            dist_pixels = self.calc_pixel_distance(p0_transformed, p1_transformed)
        else:
            dist_pixels = self.calc_pixel_distance((x0, y0), (x1, y1))
        
        dist_m = dist_pixels * self.PIXEL_TO_METER
        return dist_m / (dt_frames / fps)

    def crossed_line(self, prev_y, cur_y, line_y):
        """Kiểm tra nếu object vượt qua vạch"""
        return (prev_y < line_y <= cur_y) or (prev_y > line_y >= cur_y)
    
    def process_frame(self, frame, frame_idx, fps=25.0):
        h, w = frame.shape[:2]
        line_a_y = int(h * self.LINE_A_POS)
        line_b_y = int(h * self.LINE_B_POS)
        if self.perspective_matrix is None:
            self.setup_perspective_roi(frame.shape)

        count_line_y = line_b_y
        y_top = max(0, count_line_y - self.BAND)
        y_bot = min(h - 1, count_line_y + self.BAND)
        cv2.rectangle(frame, (0, y_top), (w, y_bot), (0, 0, 255), 2)

        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)      
        res = self.model(frame, conf=self.CONF_THRES, iou=0.5)[0]
        detections = []

        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                if cls not in {2, 3, 5, 7}:  
                    continue

                detections.append([x1, y1, x2, y2, conf])

        dets_np = np.array(detections, dtype=float) if detections else np.empty((0, 5))
        tracks = self.tracker.update(dets_np)

        current_frame_vehicle_count = 0
        self.speeding_vehicles = set()  
        for t in tracks:
            x1, y1, x2, y2, tid = t.astype(int)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid not in self.state:
                self.state[tid] = {
                    "counted": False,
                    "side": self.side_of_line(cy, line_b_y),
                    "lineA_time": None,
                    "lineB_time": None,
                    "lineA_direction": None,
                    "lineB_direction": None,
                    "speed_kmh": 0.0,
                    "speed_computed": False,
                }
                self.positions_history[tid] = [(cx, cy, frame_idx)]
            else:
                prev_cx, prev_cy, prev_frame = self.positions_history[tid][-1]
                self.positions_history[tid].append((cx, cy, frame_idx))
                if len(self.positions_history[tid]) > self.FRAME_HISTORY:
                    self.positions_history[tid].pop(0)

                cur_speed_est = self.compute_speed_m_s(self.positions_history[tid], fps)
                if cur_speed_est < self.MIN_DIST_PIXELS * self.PIXEL_TO_METER * fps:
                    cur_speed_est = 0.0

                now_time = frame_idx / fps
                if self.crossed_line(prev_cy, cy, line_a_y) and self.state[tid]["lineA_time"] is None:
                    self.state[tid]["lineA_time"] = now_time
                    self.state[tid]["lineA_direction"] = "down" if cy > prev_cy else "up"
                if self.crossed_line(prev_cy, cy, line_b_y) and self.state[tid]["lineB_time"] is None:
                    self.state[tid]["lineB_time"] = now_time
                    self.state[tid]["lineB_direction"] = "down" if cy > prev_cy else "up"

                ta = self.state[tid]["lineA_time"]
                tb = self.state[tid]["lineB_time"]
                da = self.state[tid].get("lineA_direction")
                db = self.state[tid].get("lineB_direction")

                if ta is not None and tb is not None and abs(ta - tb) > 0.1 and da == db and not self.state[tid]["speed_computed"]:
                    delta_t = abs(tb - ta)
                    if delta_t > 0:
                        raw_speed = (self.LINE_DISTANCE_M / delta_t) * 3.6
                        if raw_speed > 120:
                            raw_speed = self.state[tid]["speed_kmh"]
                        filtered_speed = self.add_speed_to_history(int(tid), raw_speed)
                        self.state[tid]["speed_kmh"] = filtered_speed
                        self.state[tid]["speed_computed"] = True

                if not self.state[tid]["speed_computed"]:
                    self.state[tid]["speed_kmh"] = cur_speed_est * 3.6

            prev_side = self.state[tid]["side"]
            cur_side = self.side_of_line(cy, line_b_y)
            count_in_band = (line_b_y - self.BAND) <= cy <= (line_b_y + self.BAND)
            if count_in_band and (cur_side != prev_side) and not self.state[tid]["counted"]:
                self.vehicle_count += 1
                current_frame_vehicle_count += 1
                self.state[tid]["counted"] = True
                self.counted_vehicles[int(tid)] = self.state[tid]["speed_kmh"]
            
            if abs(cy - line_b_y) > self.LEAVE_BAND:
                self.state[tid] = {
                    "counted": self.state[tid]["counted"],
                    "side": cur_side,
                    "lineA_time": None,
                    "lineB_time": None,
                    "lineA_direction": None,
                    "lineB_direction": None,
                    "speed_kmh": self.state[tid]["speed_kmh"],
                    "speed_computed": False,
                }

            speed = self.state[tid]["speed_kmh"]
            if speed > 60.0:
                color = (0, 0, 255)  # Đỏ
                self.speeding_vehicles.add(int(tid))
            else:
                color = (60, 220, 60)  # Xanh
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f'ID:{int(tid)}', (x1, max(15, y1 - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.putText(frame, f'{speed:.1f} km/h', (x1, max(15, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Hiển thị tổng số xe
        cv2.putText(frame, f'Vehicles: {self.vehicle_count}', (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return frame, current_frame_vehicle_count

    def get_results(self):
        """Lấy kết quả đếm xe và danh sách cảnh báo vượt tốc độ"""
        speeding_ids = set()
        for vid, speed in self.counted_vehicles.items():
            if speed > 60.0:
                speeding_ids.add(vid)
        return {
            "total_count": self.vehicle_count,
            "counted_vehicles": self.counted_vehicles,
            "speeding_ids": speeding_ids
        }
    
    def reset(self):
        """Reset trạng thái detector"""
        self.state = {}
        self.positions_history = {}
        self.counted_vehicles = {}
        self.vehicle_count = 0
        self.speed_history = {}