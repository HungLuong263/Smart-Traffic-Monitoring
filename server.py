import cv2
import numpy as np
from urllib3 import request
import uvicorn
import os
import shutil
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from test_model import VehicleDetector
from test_model_trafficSign import TrafficSignDetector
from main import VideoPipeline # Import pipeline từ main.py của bạn
import time
from fastapi.staticfiles import StaticFiles
from fastapi import Request

app = FastAPI()
app.mount("/videos", StaticFiles(directory="output_results"), name="videos")

# --- KHỞI TẠO CÁC DETECTOR (Load model 1 lần duy nhất) ---
VEHICLE_MODEL_PATH = r"C:\Users\WIN\Documents\python\yolov8_detect\runs\detect\train13\weights\best.pt"
TRAFFIC_SIGN_MODEL_PATH = r"C:\Users\WIN\Documents\python\yolov8_detect\runs\detect\traffic_sign_model\weights\best.pt"
DATA_YAML_PATH = r"C:\Users\WIN\Documents\python\yolov8_detect\new_dataset\data.yaml"

vehicle_detector = VehicleDetector(VEHICLE_MODEL_PATH)
traffic_detector = TrafficSignDetector(TRAFFIC_SIGN_MODEL_PATH, DATA_YAML_PATH)

# Khởi tạo Pipeline cho việc xử lý video file
video_pipeline = VideoPipeline(VEHICLE_MODEL_PATH, TRAFFIC_SIGN_MODEL_PATH, DATA_YAML_PATH)

# --- 1. LOGIC REAL-TIME (Giữ nguyên logic của bạn) ---
# --- 1. LOGIC REAL-TIME ---
@app.websocket("/ws/detect")
async def detection_stream(websocket: WebSocket):
    await websocket.accept()
    frame_idx = 0 
    print("✓ Client connected via WebSocket")
    prev_time = time.time()
    try:
        while True:
            # Nhận dữ liệu
            data = await websocket.receive_bytes()
            frame_idx += 1
            
            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time
            # BỌC TRY...EXCEPT Ở ĐÂY ĐỂ TRÁNH 1 FRAME LỖI LÀM SẬP CẢ WEBSOCKET
            try:
                nparr = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Nếu ảnh hỏng do đường truyền, bỏ qua luôn
                if frame is None:
                    print(f"Frame {frame_idx} bị hỏng, bỏ qua...")
                    continue
                # 🔥 FIX 1: resize chuẩn YOLO
                frame = cv2.resize(frame, (640, 640))

                # 🔥 DEBUG: kiểm tra ảnh
                detected_signs = [] 
                if frame_idx % 30 == 0:
                    print(f"Frame {frame_idx} shape: {frame.shape}")

                # XỬ LÝ AI
                processed_frame, _ = vehicle_detector.process_frame(frame, frame_idx, fps=fps)
                if frame_idx % 3 == 0:
                    _, detected_signs = traffic_detector.process_frame(processed_frame)    
                vehicles_info = []
                for tid, info in vehicle_detector.state.items():
                    vehicles_info.append({
                        "id": int(tid),
                        "speed": round(info["speed_kmh"], 1),
                        "is_counted": info["counted"]
                    })

                response = {
                    "total_vehicles": vehicle_detector.vehicle_count,
                    "current_vehicles": vehicles_info,
                    "detected_signs": detected_signs,
                    "frame_id": frame_idx
                }

                await websocket.send_json(response)
                
            except Exception as e:
                print(f"⚠️ Lỗi xử lý frame {frame_idx}: {str(e)}")
                # Cố tình KHÔNG đóng websocket, để app vẫn gửi frame tiếp theo

    except WebSocketDisconnect:
        print("✗ Client disconnected")
        vehicle_detector.reset()
        # traffic_detector.reset() # Mở ra nếu bạn đã tạo hàm này

@app.websocket("/ws/video-stream")
async def video_stream(websocket: WebSocket):
    await websocket.accept()
    print("🎬 Client connected for VIDEO STREAM")

    try:
        # Nhận video từ Flutter
        video_bytes = await websocket.receive_bytes()

        temp_path = "temp_stream.mp4"
        with open(temp_path, "wb") as f:
            f.write(video_bytes)

        cap = cv2.VideoCapture(temp_path)
        frame_idx = 0
        prev_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # FPS realtime
            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time

            try:
                # resize chuẩn YOLO
                frame = cv2.resize(frame, (640, 640))

                # 🔥 xử lý AI
                processed_frame, _ = vehicle_detector.process_frame(
                    frame, frame_idx, fps=fps
                )

                # encode thành JPEG
                _, buffer = cv2.imencode('.jpg', processed_frame)
                jpg_bytes = buffer.tobytes()

                # gửi frame về Flutter
                await websocket.send_bytes(jpg_bytes)

            except Exception as e:
                print(f"⚠️ Stream error frame {frame_idx}: {e}")

        cap.release()
        print("🎬 Stream finished")

    except WebSocketDisconnect:
        print("❌ Client disconnected stream")


# --- 2. LOGIC PICK VIDEO ---
# QUAN TRỌNG: Bỏ chữ "async" đi để FastAPI tự động cấp luồng riêng (Threadpool)
# Không làm nghẽn các request khác (như camera đang quét)
@app.post("/upload-video")
def upload_video(request: Request, file: UploadFile = File(...)):
    print(f"📥 Đang nhận video: {file.filename}")
    
    # Tạo thư mục tạm nếu chưa có
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True) # Cách viết ngắn gọn hơn
        
    temp_path = os.path.join(temp_dir, file.filename)
    
    try:
        # Lưu file video tạm thời từ điện thoại gửi lên
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Sử dụng hàm process_video
        print(f"⚙️ Đang phân tích video qua Pipeline...")
        results = video_pipeline.process_video(input_path=temp_path, show_window=False)
        
        # Sau khi xử lý xong, xóa file tạm
        if os.path.exists(temp_path):
            os.remove(temp_path)
        

        output_name = file.filename.replace(".mp4", "_result.mp4")

        video_url = f"http://192.168.1.23:8000/videos/{output_name}"

        return {
            "status": "success",
            "video_url": video_url,   # 🔥 THÊM DÒNG NÀY
            "analysis_results": results
        }
    except Exception as e:
        # Dù lỗi cũng phải dọn dẹp file rác
        if os.path.exists(temp_path):
            os.remove(temp_path)
        print(f"Lỗi khi xử lý video: {str(e)}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)