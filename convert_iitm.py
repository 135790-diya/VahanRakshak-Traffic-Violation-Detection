import os
import xml.etree.ElementTree as ET

def convert_iitm_to_yolo():
    print("--- 🔄 Starting XML to YOLO Conversion ---")
    
    # Paths based on your screenshot
    xml_folder = "iitm_dataset/Dataset-1/xmls"
    labels_folder = "iitm_dataset/Dataset-1/labels" # The new folder we will create
    
    # Map the IITM names to our new YOLO class IDs (4, 5, and 6)
    class_mapping = {
        "Bus": 4,
        "Car": 5,
        "Person": 6  # This will map to 'Pedestrian' in our data.yaml
    }
    
    # Create the output labels folder
    os.makedirs(labels_folder, exist_ok=True)
    
    converted_count = 0
    
    for filename in os.listdir(xml_folder):
        if not filename.endswith('.xml'):
            continue
            
        xml_filepath = os.path.join(xml_folder, filename)
        txt_filepath = os.path.join(labels_folder, filename.replace('.xml', '.txt'))
        
        try:
            tree = ET.parse(xml_filepath)
            root = tree.getroot()
            
            # YOLO needs the image width/height to calculate percentages (0.0 to 1.0)
            size = root.find('size')
            img_w = float(size.find('width').text)
            img_h = float(size.find('height').text)
            
            yolo_lines = []
            
            # Find every tagged object in the XML
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                
                # If it is a Bus, Car, or Person, convert it!
                if class_name in class_mapping:
                    class_id = class_mapping[class_name]
                    
                    bndbox = obj.find('bndbox')
                    xmin = float(bndbox.find('xmin').text)
                    ymin = float(bndbox.find('ymin').text)
                    xmax = float(bndbox.find('xmax').text)
                    ymax = float(bndbox.find('ymax').text)
                    
                    # Convert Pascal VOC format to YOLO format
                    x_center = ((xmin + xmax) / 2) / img_w
                    y_center = ((ymin + ymax) / 2) / img_h
                    box_w = (xmax - xmin) / img_w
                    box_h = (ymax - ymin) / img_h
                    
                    yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
            
            # Only create a txt file if we found relevant objects
            if yolo_lines:
                with open(txt_filepath, 'w') as f:
                    f.write('\n'.join(yolo_lines))
                converted_count += 1
                
        except Exception as e:
            print(f"Error reading {filename}: {e}")

    print(f"\n✅ Conversion Complete!")
    print(f"Successfully converted {converted_count} XML files into YOLO .txt format.")
    print(f"Check the '{labels_folder}' folder in your explorer!")

if __name__ == '__main__':
    convert_iitm_to_yolo()