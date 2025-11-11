import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import time
import os

# ====== Config ======
CONFIDENCE_THRESHOLD = 0.35  # ปรับความไวการตรวจจับ (0..1)
TARGET_CLASSES = ["car", "truck", "bus"]  # ตรวจจับรถยนต์/รถบรรทุก/รถเมล์ (COCO names)
MODEL_NAME = "yolov8n.pt"  # ใช้รุ่นเล็ก (ดาวน์โหลดอัตโนมัติครั้งแรก)
DEVICE = "cpu"  # ถ้ามี GPU ให้เปลี่ยนเป็น "cuda"
DISPLAY_WIDTH = 800  # Width for display window

# ====== โหลดโมเดล ======
print("Loading YOLOv8 model...")
model = YOLO(MODEL_NAME)  # จะดาวน์โหลดอัตโนมัติถ้ายังไม่มี
model.model.to(DEVICE)
print("Model loaded successfully!")

# ====== GUI App ======
class CarDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Car Detector (YOLO)")

        # Video source controls
        controls = tk.Frame(root)
        controls.pack(fill="x", padx=6, pady=6)

        self.btn_open = tk.Button(controls, text="Open Video...", command=self.open_file)
        self.btn_open.pack(side="left", padx=4)

        self.btn_cam = tk.Button(controls, text="Use Webcam", command=self.use_camera)
        self.btn_cam.pack(side="left", padx=4)

        self.btn_start = tk.Button(controls, text="Start", command=self.start)
        self.btn_start.pack(side="left", padx=4)

        self.btn_stop = tk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)

        tk.Label(controls, text="Confidence:").pack(side="left", padx=(10,2))
        self.conf_var = tk.DoubleVar(value=CONFIDENCE_THRESHOLD)
        self.conf_entry = tk.Entry(controls, textvariable=self.conf_var, width=6)
        self.conf_entry.pack(side="left")

        # Canvas for video
        self.canvas = tk.Label(root)
        self.canvas.pack()

        # Status bar
        self.status = tk.Label(root, text="Idle", anchor="w")
        self.status.pack(fill="x")

        # state
        self.cap = None
        self.running = False
        self.thread = None

    def open_file(self):
        path = filedialog.askopenfilename(title="Select video file",
                                          filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if path:
            self.release_cap()
            self.cap = cv2.VideoCapture(path)
            self.status.config(text=f"Opened file: {path}")

    def use_camera(self):
        self.release_cap()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam.")
            self.cap = None
            return
        self.status.config(text="Using webcam (0)")

    def start(self):
        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning("No source", "Please open a video file or choose 'Use Webcam' first.")
            return
        if self.running:
            return
        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_open.config(state="disabled")
        self.btn_cam.config(state="disabled")
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.btn_stop.config(state="disabled")
        self.btn_start.config(state="normal")
        self.btn_open.config(state="normal")
        self.btn_cam.config(state="normal")
        self.status.config(text="Stopped")

    def release_cap(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None

    def loop(self):
        prev_time = time.time()
        car_count = 0
        
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.status.config(text="Video finished!")
                break

            # Resize frame for display (keep aspect ratio)
            height, width = frame.shape[:2]
            if width > DISPLAY_WIDTH:
                scale = DISPLAY_WIDTH / width
                new_width = DISPLAY_WIDTH
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))

            # Run detection (ultralytics YOLO)
            conf_thr = float(self.conf_var.get())
            results = model.predict(frame, imgsz=640, conf=conf_thr, device=DEVICE, verbose=False)

            # results is a list; take first
            car_count = 0
            if len(results) > 0:
                res = results[0]
                boxes = res.boxes  # Boxes object
                # Iterate boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names.get(cls_id, str(cls_id))
                    if cls_name.lower() not in [c.lower() for c in TARGET_CLASSES]:
                        continue
                    car_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    # draw box with better visibility
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{cls_name} {conf:.2f}"
                    # Draw label background for better readability
                    cv2.rectangle(frame, (x1, y1-25), (x1+len(label)*8, y1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Convert color and show in Tkinter
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=img)
            # update label image
            self.canvas.imgtk = imgtk
            self.canvas.config(image=imgtk)

            # FPS display
            now = time.time()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0.0
            prev_time = now
            self.status.config(text=f"Running — FPS: {fps:.1f}  |  Confidence >= {conf_thr:.2f}  |  Detected: {car_count} vehicles")

            # handle GUI events
            try:
                self.root.update_idletasks()
                self.root.update()
            except:
                break

        # finished
        self.running = False
        self.btn_stop.config(state="disabled")
        self.btn_start.config(state="normal")
        self.btn_open.config(state="normal")
        self.btn_cam.config(state="normal")
        self.status.config(text="Finished / Stopped")

    def on_close(self):
        self.running = False
        self.release_cap()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = CarDetectorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
