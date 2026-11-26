import os
import shutil

def merge_iitm_to_master():
    print("--- 🚚 Starting Dataset Merge ---")
    
    # Where the new data is currently sitting
    src_images = "iitm_dataset/Dataset-1/images"
    src_labels = "iitm_dataset/Dataset-1/labels"
    
    # Where YOLO expects the data to be (your main training folder)
    dest_images = "master_traffic_violation_dataset/train/images"
    dest_labels = "master_traffic_violation_dataset/train/labels"
    
    # Ensure destination folders exist
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)
    
    files_copied = 0
    
    print("Copying files... please wait a moment.")
    
    # Go through every label we just created
    for label_file in os.listdir(src_labels):
        if not label_file.endswith('.txt'):
            continue
            
        # 1. Copy the label (.txt)
        src_label_path = os.path.join(src_labels, label_file)
        dest_label_path = os.path.join(dest_labels, label_file)
        shutil.copy(src_label_path, dest_label_path)
        
        # 2. Find and copy the matching image
        base_name = os.path.splitext(label_file)[0]
        
        # Check for common image extensions
        for ext in ['.jpg', '.jpeg', '.png']:
            img_path = os.path.join(src_images, base_name + ext)
            if os.path.exists(img_path):
                shutil.copy(img_path, os.path.join(dest_images, base_name + ext))
                break # Found the image, move to the next label
                
        files_copied += 1
        
    print(f"\n✅ Merge Complete!")
    print(f"Successfully copied {files_copied} images and labels into your master dataset.")
    print("Your VahanRakshak dataset is now expanded and ready for Phase 2 training!")

if __name__ == '__main__':
    merge_iitm_to_master()