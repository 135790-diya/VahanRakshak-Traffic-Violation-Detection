import cv2
from ultralytics import YOLO

def run_image_inference(image_path):
    print("--- 🧠 Loading VahanRakshak Phase 2 (7-Class) AI Model ---")
    
    # 1. Load your CUSTOM trained weights (Phase 2 model!)
    model = YOLO("runs/detect/vahanrakshak_phase2_7classes-2/weights/best.pt")
    
    print(f"--- 📸 Analyzing Image: {image_path} ---")
    
    # 2. Run YOLO on the single image
    # We use a strict 60% confidence threshold (0.60) and high resolution
    results = model.predict(source=image_path, conf=0.60, imgsz=1024, verbose=False)
    
    # 3. Extract the results
    result = results[0]
    
    print("\n--- 🚨 DETECTION RESULTS 🚨 ---")
    if len(result.boxes) == 0:
        print("No objects detected above 60% confidence.")
        
    # 4. Loop through the detected objects and print custom alerts
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        
        # Based on your Phase 2 7-class data.yaml
        if class_id == 0:
            print(f"🔍 DETECTED: License Plate (Conf: {confidence:.2f})")
        elif class_id == 1:
            print(f"✅ DETECTED: Rider With Helmet (Conf: {confidence:.2f})")
        elif class_id == 2:
            print(f"🚨 ALERT: Non-Helmet Rider! (Conf: {confidence:.2f})")
        elif class_id == 3:
            print(f"🚨 ALERT: Triple Riding Violation! (Conf: {confidence:.2f})")
        elif class_id == 4:
            print(f"🚌 DETECTED: Bus (Conf: {confidence:.2f})")
        elif class_id == 5:
            print(f"🚗 DETECTED: Car (Conf: {confidence:.2f})")
        elif class_id == 6:
            print(f"🚶 DETECTED: Pedestrian (Conf: {confidence:.2f})")
            
    # 5. Draw the bounding boxes on the image
    annotated_image = result.plot(line_width=2)
    
    # 6. Display the final analyzed image
    cv2.imshow("VahanRakshak Image Analysis", annotated_image)
    print("\nPress ANY KEY on your keyboard (while the window is active) to close it.")
    
    # Wait indefinitely until a key is pressed, then close
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # IMPORTANT: Change this to the exact name of a picture in your folder!
    # Make sure you have a picture named test_traffic_image.jpg
    run_image_inference("test_traffic_image4.jpg")