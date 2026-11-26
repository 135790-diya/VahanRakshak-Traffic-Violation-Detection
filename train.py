from ultralytics import YOLO

def build_vahanrakshak_phase2():
    print("--- 🚨 INITIALIZING PHASE 2 AI (7 CLASSES) 🚨 ---")
    
    # Starting with a blank YOLOv8 architecture to accommodate the 7 new classes
    model = YOLO("yolov8n.yaml") 

    print("--- 🚀 STARTING PHASE 2 GPU TRAINING (RTX 2050) 🚀 ---")
    
    results = model.train(
        # FIX: Pointing to the correct folder where data.yaml actually lives!
        data="master_traffic_violation_dataset/data.yaml", 
        
        # 100 Epochs for maximum accuracy on the new dataset
        epochs=100,       
        
        imgsz=640,        
        batch=16,          
        
        # Using your NVIDIA RTX 2050
        device=0,     
        workers=4,        
        
        # IMPORTANT: New name so we don't overwrite your successful Phase 1 model!
        name="vahanrakshak_phase2_7classes" 
    )
    
    print("Phase 2 Training Complete! The new 'best.pt' file is saved in the runs folder.")

if __name__ == '__main__':
    build_vahanrakshak_phase2()