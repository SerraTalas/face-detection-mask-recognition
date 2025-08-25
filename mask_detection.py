import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import re
import sys
import urllib.request

def download_cascade_file():
    cascade_url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    cascade_path = "haarcascade_frontalface_default.xml"
    
    if not os.path.exists(cascade_path):
        print("Cascade dosyası indiriliyor...")
        try:
            urllib.request.urlretrieve(cascade_url, cascade_path)
            print("Cascade dosyası başarıyla indirildi.")
        except Exception as e:
            print(f"Cascade dosyası indirilemedi: {str(e)}")
            sys.exit(1)
    
    return cascade_path

# Windows için yol ayarları
def get_safe_path(path):
    # Türkçe karakterleri düzelt
    path = path.encode('ascii', 'ignore').decode('ascii')
    # Windows yol ayracını düzelt
    return os.path.normpath(path)

# Veri seti yolları
dataset_path = get_safe_path("FMD_DATASET")
with_mask_path = get_safe_path(os.path.join(dataset_path, "with_mask"))
without_mask_path = get_safe_path(os.path.join(dataset_path, "without_mask"))

# Haar Cascade sınıflandırıcısını yükle
try:
    cascade_path = download_cascade_file()
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    if face_cascade.empty():
        raise IOError('Haar Cascade sınıflandırıcısı yüklenemedi.')
        
except Exception as e:
    print(f"Hata: {str(e)}")
    print("OpenCV kurulumunuzu kontrol edin ve gerekirse yeniden yükleyin:")
    print("pip uninstall opencv-python")
    print("pip install opencv-python")
    sys.exit(1)

# İstatistik değişkenleri
stats = {
    'maske_tespit_edildi': 0,
    'maske_tespit_edilemedi': 0,
    'maskesiz_yuz': 0,
    'bulanik_goruntu': 0,
    'renk_tespiti': 0
}

def is_blurry(image, threshold=100):
    # Laplacian varyansı ile bulanıklık tespiti
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_var = laplacian.var() #Yüksek varyans → Görüntü net (çok sayıda farklı kenar var) Düşük varyans → Görüntü bulanık (kenarlar silik veya yok)


    # Piksel değişim analizi
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    gradient_var = gradient_magnitude.var()
    
    # Her iki metodu birleştir
    blur_score = (laplacian_var + gradient_var) / 2
    return blur_score < threshold, blur_score

def remove_blur(image):
    # Görüntüyü büyüt
    scale_percent = 150
    width = int(image.shape[1] * scale_percent / 100)
    height = int(image.shape[0] * scale_percent / 100)
    img = cv2.resize(image, (width, height))
    
    # Gürültü azaltma
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Keskinleştirme
    kernel = np.array([[-1,-1,-1],
                      [-1, 9,-1],
                      [-1,-1,-1]])
    img = cv2.filter2D(img, -1, kernel)
    
    # Kontrast artırma
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    enhanced = cv2.merge((cl,a,b))
    img = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    return img

def detect_mask_edges(img):
    # Kenar tespiti
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return edges

def analyze_mask_shape(mask_region):
    # Maske şekil analizi
    contours, _ = cv2.findContours(mask_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0
    
    # En büyük konturu al
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)
    
    # Dairesellik hesapla
    circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
    
    # Maske şekli için eşik değerleri
    return circularity > 0.6, circularity

def calculate_confidence_score(color_score, edge_score, shape_score):
    # Güven skoru hesaplama
    weights = {
        'color': 0.5,
        'edge': 0.3,
        'shape': 0.2
    }
    return (color_score * weights['color'] + 
            edge_score * weights['edge'] + 
            shape_score * weights['shape'])

def is_skin_color(hsv_pixel):
    # Cilt tonu HSV aralığı (farklı ten renkleri için geniş tutuldu)
    h, s, v = hsv_pixel
    return (
        (0 <= h <= 25 and 30 <= s <= 180 and 60 <= v <= 255) or
        (160 <= h <= 180 and 30 <= s <= 180 and 60 <= v <= 255)
    )

def detect_mask_by_color(img):
    # Görüntünün alt yarısını al
    height = img.shape[0]
    lower_half = img[int(height*0.55):int(height*0.85), :]  # Daha dar bir alan (burun altı-çene)
    
    # HSV renk uzayına çevir
    hsv = cv2.cvtColor(lower_half, cv2.COLOR_BGR2HSV) # renk sınıflandırmasını kolaylaştırır
    
    # Maske renk aralıklarını daralt
    color_ranges = [
        (np.array([100, 60, 80]), np.array([125, 255, 255])),  # Açık mavi (daha dar)
        (np.array([0, 0, 210]), np.array([180, 30, 255])),     # Beyaz (daha parlak)
        (np.array([0, 0, 0]), np.array([180, 80, 60])),        # Siyah (daha koyu)
    ]
    
    best_mask = None
    best_score = 0
    best_color = "Bilinmeyen"
    
    for idx, (lower, upper) in enumerate(color_ranges):
        mask = cv2.inRange(hsv, lower, upper)
        # Cilt tonlarını hariç tut
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                if mask[y, x] > 0 and is_skin_color(hsv[y, x]):
                    mask[y, x] = 0
        score = np.sum(mask)
        if score > best_score:
            best_score = score
            best_mask = mask
            if idx == 0:
                best_color = "Mavi"
            elif idx == 1:
                best_color = "Beyaz"
            else:
                best_color = "Siyah"
    if best_score > 1200:
        start_y = int(height*0.55)
        end_y = int(height*0.85)
        return True, start_y, end_y, best_mask, best_score, best_color
    return False, 0, 0, None, 0, "Bilinmeyen"

def expand_mask_region(img, mask, start_x, start_y, width, height, color_range, threshold=0.7, face_box=None):
    # Orijinal görüntünün HSV dönüşümü
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Genişletilmiş bölge için başlangıç değerleri
    new_start_x = start_x
    new_start_y = start_y
    new_width = width
    new_height = height
    
    # Yüz kutusu sınırları (varsa)
    if face_box is not None:
        fx, fy, fw, fh = face_box
    else:
        fx, fy, fw, fh = 0, 0, img.shape[1], img.shape[0]
    
    # Sol tarafı kontrol et
    while new_start_x > fx:
        region = hsv[new_start_y:new_start_y+new_height, new_start_x-1:new_start_x]
        if np.mean(cv2.inRange(region, color_range[0], color_range[1])) > threshold * 255:
            new_start_x -= 1
            new_width += 1
        else:
            break
    # Sağ tarafı kontrol et
    while new_start_x + new_width < fx + fw:
        region = hsv[new_start_y:new_start_y+new_height, new_start_x+new_width:new_start_x+new_width+1]
        if np.mean(cv2.inRange(region, color_range[0], color_range[1])) > threshold * 255:
            new_width += 1
        else:
            break
    # Üst tarafı kontrol et
    while new_start_y > fy:
        region = hsv[new_start_y-1:new_start_y, new_start_x:new_start_x+new_width]
        if np.mean(cv2.inRange(region, color_range[0], color_range[1])) > threshold * 255:
            new_start_y -= 1
            new_height += 1
        else:
            break
    # Alt tarafı kontrol et
    while new_start_y + new_height < fy + fh:
        region = hsv[new_start_y+new_height:new_start_y+new_height+1, new_start_x:new_start_x+new_width]
        if np.mean(cv2.inRange(region, color_range[0], color_range[1])) > threshold * 255:
            new_height += 1
        else:
            break
    # Minimum boyut kontrolü (çok küçük kutuları engelle)
    min_w, min_h = int(fw*0.3), int(fh*0.15)
    if new_width < min_w:
        new_width = min_w
    if new_height < min_h:
        new_height = min_h
    return new_start_x, new_start_y, new_width, new_height

def preprocess_image(img):
    # Griye çevir
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Keskinleştirme
    kernel = np.array([[-1,-1,-1],
                      [-1, 9,-1],
                      [-1,-1,-1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    
    # Kontrast artırma
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(sharpened)
    
    return enhanced

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def show_images_with_detection(image_path, category):
    # Görüntüyü oku
    img = cv2.imread(image_path)
    if img is None:
        print(f"Hata: {image_path} dosyası okunamadı")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Bulanıklık kontrolü
    is_blurry_img, blur_score = is_blurry(img)
    if is_blurry_img:
        stats['bulanik_goruntu'] += 1
        print(f"Bulanık görüntü tespit edildi: {image_path}")
        print(f"Bulanıklık skoru: {blur_score:.2f}")
        img = remove_blur(img)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Görüntüyü ön işle
    processed_img = preprocess_image(img)
    
    # Yüz tespiti yap
    faces = face_cascade.detectMultiScale(processed_img, 1.1, 4)
    
    # Tüm işlem adımlarını tek bir figürde göster
    plt.figure(figsize=(20, 10))
    
    # 1. Orijinal Görüntü
    plt.subplot(231)
    plt.imshow(img_rgb)
    plt.title('1. Orijinal Görüntü')
    plt.axis('off')
    
    # 2. Gri Tonlamalı ve Keskinleştirilmiş
    plt.subplot(232)
    plt.imshow(cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB))
    plt.title('2. Gri Tonlamalı ve Keskinleştirilmiş')
    plt.axis('off')
    
    if len(faces) > 0:
        # En büyük yüzü bul
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # 3. Yüz Tespiti
        face_detected = img_rgb.copy()
        cv2.rectangle(face_detected, (x, y), (x + w, y + h), (255, 0, 0), 2)
        plt.subplot(233)
        plt.imshow(face_detected)
        plt.title('3. Yüz Tespiti')
        plt.axis('off')
        
        # Maske bölgesini ayarla
        mask_y = y + int(h * 0.55)
        mask_h = int(h * 0.45)
        mask_x = x + int(w * 0.05)
        mask_w = int(w * 0.90)
        
        # Yüzün alt kısmını al
        lower_half = img[mask_y:mask_y+mask_h, mask_x:mask_x+mask_w]
        hsv = cv2.cvtColor(lower_half, cv2.COLOR_BGR2HSV)
        
        # 4. HSV Dönüşümü
        plt.subplot(234)
        plt.imshow(hsv)
        plt.title('4. HSV Dönüşümü')
        plt.axis('off')
        
        # Maske renk aralıkları
        color_ranges = [
            (np.array([100, 60, 80]), np.array([125, 255, 255])),  # Açık mavi
            (np.array([0, 0, 210]), np.array([180, 30, 255])),     # Beyaz
            (np.array([0, 0, 0]), np.array([180, 80, 60])),        # Siyah
        ]
        
        best_mask = None
        best_score = 0
        best_color = "Bilinmeyen"
        best_color_range = None
        
        for idx, (lower, upper) in enumerate(color_ranges):
            mask = cv2.inRange(hsv, lower, upper)
            for yy in range(mask.shape[0]):
                for xx in range(mask.shape[1]):
                    if mask[yy, xx] > 0 and is_skin_color(hsv[yy, xx]):
                        mask[yy, xx] = 0
            score = np.sum(mask)
            if score > best_score:
                best_score = score
                best_mask = mask
                best_color_range = (lower, upper)
                if idx == 0:
                    best_color = "Mavi"
                elif idx == 1:
                    best_color = "Beyaz"
                else:
                    best_color = "Siyah"
        
        # 5. En İyi Maske Tespiti
        plt.subplot(235)
        if (best_mask is not None and isinstance(best_mask, np.ndarray) and best_mask.size > 0 and best_mask.dtype != object):
            plt.imshow(best_mask, cmap='gray')
            plt.title(f'5. En İyi Maske Tespiti ({best_color})')
        else:
            plt.imshow(img_rgb)
            plt.title('5. Maske Tespit Edilemedi')
        plt.axis('off')
        
        if best_score > 1200:
            # Kenar tespiti
            edges = detect_mask_edges(lower_half)
            edge_score = np.sum(edges) / (edges.shape[0] * edges.shape[1])
            has_shape, shape_score = analyze_mask_shape(best_mask)
            confidence = calculate_confidence_score(
                best_score / 2000,
                edge_score,
                shape_score
            )
            
            if confidence > 0.7:
                # Maske bölgesini genişlet
                new_x, new_y, new_w, new_h = expand_mask_region(
                    img, best_mask, mask_x, mask_y, mask_w, mask_h, best_color_range, threshold=0.7, face_box=(x, y, w, h)
                )
                
                # 6. Final Sonuç
                final_result = img_rgb.copy()
                cv2.rectangle(final_result, (new_x, new_y), (new_x + new_w, new_y + new_h), (0, 255, 0), 2)
                cv2.putText(final_result, f"Maske Var ({best_color}, Güven: {confidence:.2f})", (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                plt.subplot(236)
                plt.imshow(final_result)
                plt.title('6. Final Sonuç')
                plt.axis('off')
                
                stats['maske_tespit_edildi'] += 1
            else:
                # Kenar tespiti başarısız olduğunda renk tabanlı maske tespitini dene
                has_mask, start_y, end_y, color_mask, color_score, mask_color = detect_mask_by_color(img)
                if has_mask:
                    # Renk tabanlı maske tespiti başarılı
                    final_result = img_rgb.copy()
                    cv2.rectangle(final_result, (x, start_y), (x + w, end_y), (0, 255, 0), 2)
                    cv2.putText(final_result, f"Maske Var ({mask_color}, Renk Tabanlı)", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    plt.subplot(236)
                    plt.imshow(final_result)
                    plt.title('6. Renk Tabanlı Maske Tespiti')
                    plt.axis('off')
                    
                    stats['maske_tespit_edildi'] += 1
                    stats['renk_tespiti'] += 1
                else:
                    # Maske tespit edilemedi
                    final_result = img_rgb.copy()
                    cv2.rectangle(final_result, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(final_result, "Maske Yok", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    plt.subplot(236)
                    plt.imshow(final_result)
                    plt.title('6. Maske Yok')
                    plt.axis('off')
                    stats['maskesiz_yuz'] += 1
        else:
            # Maske tespit edilemedi
            final_result = img_rgb.copy()
            cv2.rectangle(final_result, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(final_result, "Maske Yok", (x, y-10),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            plt.subplot(236)
            plt.imshow(final_result)
            plt.title('6. Maske Yok')
            plt.axis('off')
            stats['maskesiz_yuz'] += 1
    else:
        # Yüz tespit edilemedi
        plt.subplot(233)
        plt.imshow(img_rgb)
        plt.title('3. Yüz Tespit Edilemedi')
        plt.axis('off')
        
        plt.subplot(234)
        plt.imshow(img_rgb)
        plt.title('4. HSV Dönüşümü Yapılamadı')
        plt.axis('off')
        
        plt.subplot(235)
        plt.imshow(img_rgb)
        plt.title('5. Maske Tespiti Yapılamadı')
        plt.axis('off')
        
        plt.subplot(236)
        plt.imshow(img_rgb)
        plt.title('6. Yüz Tespit Edilemedi')
        plt.axis('off')
        
        stats['maske_tespit_edilemedi'] += 1
    
    plt.tight_layout()
    plt.show()

def process_dataset():
    # Maske takan yüzler (simple klasöründen)
    with_mask_dir = os.path.join(with_mask_path, "simple")
    with_mask_images = []
    for img_name in sorted(os.listdir(with_mask_dir), key=natural_sort_key):
        if img_name.endswith(('.jpg', '.jpeg', '.png')):
            with_mask_images.append((os.path.join(with_mask_dir, img_name), "Maske Takan"))
    
    # Maske takmayan yüzler (simple klasöründen)
    without_mask_dir = os.path.join(without_mask_path, "simple")
    without_mask_images = []
    for img_name in sorted(os.listdir(without_mask_dir), key=natural_sort_key):
        if img_name.endswith(('.jpg', '.jpeg', '.png')):
            without_mask_images.append((os.path.join(without_mask_dir, img_name), "Maske Takmayan"))
    
    #10 maske takan ve ilk 5 maske takmayan görüntüyü seç
    selected_images = with_mask_images[:10] + without_mask_images[:5]
    
    print(f"\nSeçilen görüntüler:")
    print(f"Maske takan görüntü sayısı: 10")
    print(f"Maske takmayan görüntü sayısı: 5")
    
    # Seçilen görüntüleri işle
    for img_path, category in selected_images:
        print(f"\nİşleniyor: {os.path.basename(img_path)} - {category}")
        show_images_with_detection(img_path, category)
    
    # İstatistikleri yazdır
    print("\n=== İstatistikler ===")
    print(f"Maske tespit edilen yüz sayısı: {stats['maske_tespit_edildi']}")
    print(f"Maske tespit edilemeyen yüz sayısı: {stats['maske_tespit_edilemedi']}")
    print(f"Maskesiz yüz sayısı: {stats['maskesiz_yuz']}")
    print(f"Bulanık görüntü sayısı: {stats['bulanik_goruntu']}")
    print(f"Renk analizi ile tespit edilen maske sayısı: {stats['renk_tespiti']}")

if __name__ == "__main__":
    process_dataset() 