import cv2
import numpy as np
import random

def check_overlap(new_box, existing_boxes):
    # new_box = (x, y, w, h)
    nx, ny, nw, nh = new_box
    for (ex, ey, ew, eh) in existing_boxes:
        # AABB (Axis-Aligned Bounding Box) Çarpışma Testi
        if nx < ex + ew and nx + nw > ex and ny < ey + eh and ny + nh > ey:
            return True # Üst üste bindi
    return False

def generate_synthetic_image(bg_image, num_shapes=5):
    h, w, _ = bg_image.shape
    existing_boxes = []
    
    for _ in range(num_shapes):
        # 2x2 ve 4x4 orantısını temsil eden boyutlar
        size = random.choice([20, 40]) 
        color = (0, 0, 255) if size == 20 else (255, 0, 0) # 20'likler Kırmızı, 40'lıklar Mavi
        
        placed = False
        attempts = 0
        while not placed and attempts < 100:
            x = random.randint(0, w - size)
            y = random.randint(0, h - size)
            
            if not check_overlap((x, y, size, size), existing_boxes):
                cv2.rectangle(bg_image, (x, y), (x + size, y + size), color, -1)
                existing_boxes.append((x, y, size, size))
                placed = True
            attempts += 1
            
    return bg_image

# Örnek Kullanım:
# bg = np.ones((500, 500, 3), dtype=np.uint8) * 255
# result = generate_synthetic_image(bg)
# cv2.imwrite("synthetic_sample.jpg", result)
