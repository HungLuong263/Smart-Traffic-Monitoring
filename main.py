import cv2
import os
import sys
from test_model import VehicleDetector
from test_model_trafficSign import TrafficSignDetector


class VideoPipeline:
   
    
    def __init__(self, vehicle_model_path, traffic_sign_model_path, data_yaml_path):
        
        print("\n" + "="*60)
        print("INITIALIZING PIPELINE")
        print("="*60)
        
        print("\n Loading Vehicle Detector...")
        self.vehicle_detector = VehicleDetector(vehicle_model_path)
        
        print(" Loading Traffic Sign Detector...")
        self.traffic_detector = TrafficSignDetector(traffic_sign_model_path, data_yaml_path)
        
        print("✓ Pipeline initialized successfully!\n")
    
    def select_video(self):
        """Chọn file video từ dialog hoặc nhập từ terminal"""
        print("\n📹 Selecting video file...")
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            
            file_path = filedialog.askopenfilename(
                title="Chọn file video",
                filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
            )
            root.destroy()
            
            if file_path:
                return file_path
            else:
                # Nếu user hủy dialog
                return self._input_video_from_terminal()
        except Exception as e:
            print(f"  GUI dialog error: {e}")
            print("Falling back to terminal input...\n")
            return self._input_video_from_terminal()
    
    def _input_video_from_terminal(self):
        """Nhập đường dẫn video từ terminal"""
        while True:
            video_path = input("📝 Enter video path (or 'exit' to quit): ").strip()
            
            if video_path.lower() == 'exit':
                return None
            
            if not video_path:
                print(" Path cannot be empty. Try again.")
                continue
            
            if not os.path.exists(video_path):
                print(f" File not found: {video_path}")
                continue
            
            return video_path
    
    def process_video(self, input_path=None, output_path=None, show_window=False):
        
        try:
            if input_path is None:
                print(" Opening file selection dialog")
                input_path = self.select_video()
                if not input_path:
                    print(" No video selected")
                    return None
            
            # Kiểm tra file video
            if not os.path.exists(input_path):
                raise FileNotFoundError(f" Không tìm thấy video: {input_path}")
            
            print(f"✓ Video selected: {input_path}\n")
            
            # Mở video
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise RuntimeError(f" Không mở được video: {input_path}")
            
            # Lấy thông tin video
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0:
                fps = 25.0
            
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Chuẩn bị output
            if output_path is None:
                base_name = os.path.splitext(os.path.basename(input_path))[0]
                os.makedirs("output_results", exist_ok=True)
                output_path = os.path.join("output_results", f"{base_name}_result.mp4")
            
            # Setup video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
            
            print("\n" + "="*60)
            print("PROCESSING VIDEO")
            print("="*60)
            print(f"Input: {os.path.basename(input_path)}")
            print(f"Resolution: {frame_width}x{frame_height}")
            print(f"FPS: {fps}")
            print(f"Total frames: {total_frames}")
            print(f"Output: {output_path}")
            print("="*60 + "\n")
            
            self.vehicle_detector.reset()
            self.traffic_detector.reset()
            
            frame_idx = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                
                if frame_idx % 30 == 0:
                    progress = (frame_idx * 100) // total_frames
                    bar_length = 20
                    filled = progress // 5
                    bar = f"[{'█' * filled}{'░' * (bar_length - filled)}]"
                    print(f"\r{bar} {progress}% ({frame_idx}/{total_frames})", end="", flush=True)
                

                frame, _ = self.vehicle_detector.process_frame(frame, frame_idx, fps)
                
                frame, detected_signs = self.traffic_detector.process_frame(frame)
                

                cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", (frame_width - 250, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"Signs detected: {len(detected_signs)}", (frame_width - 250, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                

                out.write(frame)

                if show_window:
                    cv2.imshow("Video Processing", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            

            cap.release()
            out.release()
            if show_window:
                cv2.destroyAllWindows()
            
            print("\n\n" + "="*60)
            print("PROCESSING COMPLETED")
            print("="*60)
            

            vehicle_results = self.vehicle_detector.get_results()
            traffic_results = self.traffic_detector.get_results()

            print(f"\n VEHICLE DETECTION RESULTS")
            print("-" * 60)
            print(f"Total vehicles crossed: {vehicle_results['total_count']}")
            if vehicle_results['counted_vehicles']:
                print(f"\nVehicle details (ID | Speed):")
                for vehicle_id in sorted(vehicle_results['counted_vehicles'].keys()):
                    speed = vehicle_results['counted_vehicles'][vehicle_id]
                    print(f"  ID: {vehicle_id:3d} | Speed: {speed:6.1f} km/h")
            print("-" * 60)
            

            print(f"\n TRAFFIC SIGN DETECTION RESULTS")
            print("-" * 60)
            print(f"Total signs detected: {traffic_results['total_detections']}")
            if traffic_results['signs_summary']:
                sorted_signs = sorted(traffic_results['signs_summary'].items(), 
                                    key=lambda x: x[1], reverse=True)
                print(f"\nTraffic signs:")
                for i, (sign_name, count) in enumerate(sorted_signs, 1):
                    print(f"  {i}. {sign_name}: {count}")
            print("-" * 60)
            

            self._save_results(input_path, vehicle_results, traffic_results)
            
            print(f"\n✓ Output video: {output_path}\n")
            
            return {
                "output_video": output_path,
                "vehicle_results": vehicle_results,
                "traffic_results": traffic_results
            }
        
        except Exception as e:
            print(f"\n Error during processing: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _save_results(self, input_path, vehicle_results, traffic_results):
        """Lưu kết quả vào file text, thêm cảnh báo vượt tốc độ"""
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        os.makedirs("results", exist_ok=True)

        result_file = os.path.join("results", f"{base_name}_report.txt")

        speeding_ids = vehicle_results.get('speeding_ids', set())

        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("AI DETECTION ANALYSIS REPORT\n")
            f.write("="*70 + "\n\n")

            f.write("VIDEO INFORMATION\n")
            f.write("-"*70 + "\n")
            f.write(f"Input: {input_path}\n")
            f.write(f"Analysis date: {os.path.getctime(input_path)}\n\n")

            # Kết quả detect xe
            f.write("VEHICLE DETECTION RESULTS\n")
            f.write("-"*70 + "\n")
            f.write(f"Total vehicles crossed: {vehicle_results['total_count']}\n\n")

            if vehicle_results['counted_vehicles']:
                f.write("Vehicle Details:\n")
                for vehicle_id in sorted(vehicle_results['counted_vehicles'].keys()):
                    speed = vehicle_results['counted_vehicles'][vehicle_id]
                    if vehicle_id in speeding_ids:
                        f.write(f"!!! WARNING: ID: {vehicle_id:3d} | Speed: {speed:6.1f} km/h (OVERSPEED)\n")
                    else:
                        f.write(f"  ID: {vehicle_id:3d} | Speed: {speed:6.1f} km/h\n")
            f.write("\n")

            # Kết quả detect biển báo
            f.write("TRAFFIC SIGN DETECTION RESULTS\n")
            f.write("-"*70 + "\n")
            f.write(f"Total signs detected: {traffic_results['total_detections']}\n\n")

            if traffic_results['signs_summary']:
                sorted_signs = sorted(traffic_results['signs_summary'].items(), 
                                    key=lambda x: x[1], reverse=True)
                f.write("Traffic Signs:\n")
                for i, (sign_name, count) in enumerate(sorted_signs, 1):
                    f.write(f"  {i}. {sign_name}: {count}\n")

            f.write("\n" + "="*70 + "\n")

        print(f"✓ Results saved: {result_file}")


def main():
    print("\n" + "█"*60)
    print("UNIFIED VIDEO ANALYSIS PIPELINE")
    print("Vehicle Counting + Traffic Sign Detection")
    print("█"*60 + "\n")
    
    VEHICLE_MODEL_PATH = r"C:\Users\WIN\Documents\python\yolov8_detect\runs\detect\train13\weights\best.pt"
    TRAFFIC_SIGN_MODEL_PATH = r"C:\Users\WIN\Documents\python\yolov8_detect\runs\detect\traffic_sign_model\weights\best.pt"
    DATA_YAML_PATH = r"C:\Users\WIN\Documents\python\yolov8_detect\new_dataset\data.yaml"
    
    try:
        # Tạo pipeline
        print(" Initializing pipeline...")
        pipeline = VideoPipeline(VEHICLE_MODEL_PATH, TRAFFIC_SIGN_MODEL_PATH, DATA_YAML_PATH)
        
        # Xử lý video
        print("\n Starting video processing...")
        result = pipeline.process_video(show_window=False)
        
        if result:
            print(" Analysis completed successfully!")
        else:
            print("  Processing was cancelled or failed")
        
    except FileNotFoundError as e:
        print(f" File not found: {e}")
        sys.exit(1)
    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

