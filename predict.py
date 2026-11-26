import cv2
from ultralytics import YOLO

def run_vahanrakshak_inference():
    print("--- 🧠 Loading VahanRakshak 100-Epoch AI Model ---")
    
    # Pointing exactly to your newly trained, highly accurate brain!
    model = YOLO("runs/detect/vahanrakshak_100_epoch_final/weights/best.pt")
    
    print("--- 🚨 Starting Real-Time Violation Monitor ---")
    
    # Use OpenCV to read the video for custom frame-by-frame analysis
    video_path = "test_traffic.mp4"
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("End of video stream.")
            break
            
        # Run YOLO on the current frame (verbose=False keeps terminal clean for alerts)
        results = model.predict(frame, conf=0.40, verbose=False)
        
        # Analyze predictions to trigger ALERTS
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # Based on your data.yaml: 0=Plate, 1=WithHelmet, 2=WithoutHelmet, 3=TripleRiding
                if class_id == 2:
                    print(f"🚨 ALERT: Non-Helmet Rider! (Conf: {confidence:.2f})")
                elif class_id == 3:
                    print(f"🚨 ALERT: Triple Riding Violation! (Conf: {confidence:.2f})")
                    
        # Draw the bounding boxes on the frame
        annotated_frame = results[0].plot(line_width=2)
        
        # Display the live video feed in a window
        cv2.imshow("VahanRakshak Live Monitor", annotated_frame)
        
        # Press 'q' on your keyboard to safely close the window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_vahanrakshak_inference()