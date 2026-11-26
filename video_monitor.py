import cv2
from ultralytics import YOLO

def run_video_monitor(video_path):
    print("--- 🧠 Loading VahanRakshak Phase 2 (7-Class) AI Model ---")
    
    # Pointing exactly to your new Phase 2 model!
    # Notice the "-2" at the end of the folder name based on your terminal output
    model = YOLO("runs/detect/vahanrakshak_phase2_7classes-2/weights/best.pt")
    
    print(f"--- 🚦 Opening Video Stream: {video_path} ---")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not find or open the video file.")
        return

    while cap.isOpened():
        # Read the video frame by frame
        success, frame = cap.read()
        if not success:
            print("End of video stream.")
            break
            
        # Run YOLO on the current frame
        results = model.predict(frame, conf=0.40, verbose=False)
        
        # Analyze predictions to trigger ALERTS
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # Based on data.yaml: 0=Plate, 1=WithHelmet, 2=WithoutHelmet, 3=TripleRiding, 4=Bus, 5=Car, 6=Pedestrian
                if class_id == 2:
                    print(f"🚨 ALERT: Non-Helmet Rider! (Conf: {confidence:.2f})")
                elif class_id == 3:
                    print(f"🚨 ALERT: Triple Riding! (Conf: {confidence:.2f})")
                elif class_id == 4:
                    print(f"🚌 DETECTED: Bus (Conf: {confidence:.2f})")
                elif class_id == 5:
                    pass # We will skip printing cars just so the terminal doesn't get too spammy!
                elif class_id == 6:
                    print(f"🚶 DETECTED: Pedestrian (Conf: {confidence:.2f})")
                    
        # Draw the bounding boxes on the frame
        annotated_frame = results[0].plot(line_width=2)
        
        # Display the live video feed
        cv2.imshow("VahanRakshak Phase 2 Monitor", annotated_frame)
        
        # Press the 'q' key on your keyboard to stop the video
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # Make sure this points to your video! 
    # Try to find a video on YouTube that has cars, buses, and pedestrians to test the new classes!
    run_video_monitor("test_traffic.mp4")