import os
import uuid
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse

app = FastAPI()

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class SimpleRetouchFilters:
    """Simple and fast retouch filters without float conversion issues"""
    
    @staticmethod
    def resize_if_large(image: np.ndarray, max_size: int = 1920) -> tuple:
        """Resize large images for faster processing"""
        h, w = image.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return resized, (h, w)
        return image, None
    
    @staticmethod
    def enhance_brightness(image: np.ndarray) -> np.ndarray:
        """Enhance brightness and exposure"""
        return cv2.convertScaleAbs(image, alpha=1.15, beta=12)
    
    @staticmethod
    def enhance_contrast(image: np.ndarray) -> np.ndarray:
        """Enhance contrast using CLAHE"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    @staticmethod
    def enhance_colors(image: np.ndarray) -> np.ndarray:
        """Boost color saturation"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        # Increase saturation by 25%
        s = np.clip(s * 1.25, 0, 255).astype(np.uint8)
        enhanced = cv2.merge([h, s, v])
        return cv2.cvtColor(enhanced, cv2.COLOR_HSV2BGR)
    
    @staticmethod
    def smooth_skin(image: np.ndarray) -> np.ndarray:
        """Smooth skin using bilateral filter"""
        return cv2.bilateralFilter(image, 9, 75, 75)
    
    @staticmethod
    def smooth_simple(image: np.ndarray) -> np.ndarray:
        """Simple Gaussian smoothing"""
        smoothed = cv2.GaussianBlur(image, (7, 7), 0)
        return cv2.addWeighted(image, 0.5, smoothed, 0.5, 0)
    
    @staticmethod
    def sharpen_details(image: np.ndarray) -> np.ndarray:
        """Sharpen image details"""
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        sharpened = cv2.filter2D(image, -1, kernel)
        return cv2.addWeighted(image, 0.7, sharpened, 0.3, 0)
    
    @staticmethod
    def create_comparison(original: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
        """Create side-by-side comparison image with labels"""
        h, w = original.shape[:2]
        
        # Resize both images to same size if needed
        if original.shape != enhanced.shape:
            enhanced = cv2.resize(enhanced, (w, h))
        
        # Create comparison canvas
        comparison = np.hstack([original, enhanced])
        
        # Add text labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.8, min(w, h) / 800)
        thickness = max(2, int(font_scale * 2))
        
        # Add "ORIGINAL" label
        cv2.putText(comparison, "ORIGINAL", (20, 50), font, font_scale, 
                   (255, 255, 255), thickness + 2, cv2.LINE_AA)
        cv2.putText(comparison, "ORIGINAL", (20, 50), font, font_scale, 
                   (0, 0, 255), thickness, cv2.LINE_AA)
        
        # Add "ENHANCED" label
        cv2.putText(comparison, "ENHANCED", (w + 20, 50), font, font_scale, 
                   (255, 255, 255), thickness + 2, cv2.LINE_AA)
        cv2.putText(comparison, "ENHANCED", (w + 20, 50), font, font_scale, 
                   (0, 255, 0), thickness, cv2.LINE_AA)
        
        # Add center divider line
        cv2.line(comparison, (w, 0), (w, h), (255, 255, 255), 3)
        
        return comparison
    
    @staticmethod
    def full_retouch(image: np.ndarray) -> np.ndarray:
        """Complete retouch pipeline"""
        img, original_size = SimpleRetouchFilters.resize_if_large(image)
        
        # Step 1: Enhance brightness
        result = SimpleRetouchFilters.enhance_brightness(img)
        
        # Step 2: Smooth
        result = SimpleRetouchFilters.smooth_simple(result)
        
        # Step 3: Enhance contrast
        result = SimpleRetouchFilters.enhance_contrast(result)
        
        # Step 4: Enhance colors
        result = SimpleRetouchFilters.enhance_colors(result)
        
        # Step 5: Sharpen
        result = SimpleRetouchFilters.sharpen_details(result)
        
        if original_size:
            result = cv2.resize(result, (original_size[1], original_size[0]), 
                              interpolation=cv2.INTER_LANCZOS4)
        
        return result
    
    @staticmethod
    def ultra_fast_retouch(image: np.ndarray) -> np.ndarray:
        """Ultra fast minimal processing"""
        img, original_size = SimpleRetouchFilters.resize_if_large(image, max_size=1280)
        
        # Quick brightness
        result = cv2.convertScaleAbs(img, alpha=1.12, beta=10)
        
        # Quick smooth
        smoothed = cv2.GaussianBlur(result, (5, 5), 0)
        result = cv2.addWeighted(result, 0.6, smoothed, 0.4, 0)
        
        # Quick sharpen
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        result = cv2.filter2D(result, -1, kernel)
        
        if original_size:
            result = cv2.resize(result, (original_size[1], original_size[0]))
        
        return result
    
    @staticmethod
    def skin_smooth_retouch(image: np.ndarray) -> np.ndarray:
        """Focus on skin smoothing with bilateral filter"""
        img, original_size = SimpleRetouchFilters.resize_if_large(image)
        
        # Brightness
        result = SimpleRetouchFilters.enhance_brightness(img)
        
        # Bilateral smoothing (better for skin)
        result = SimpleRetouchFilters.smooth_skin(result)
        
        # Contrast
        result = SimpleRetouchFilters.enhance_contrast(result)
        
        # Subtle sharpening
        result = SimpleRetouchFilters.sharpen_details(result)
        
        if original_size:
            result = cv2.resize(result, (original_size[1], original_size[0]))
        
        return result


@app.post("/retouch/full")
async def full_retouch(file: UploadFile = File(...)):
    """Complete retouch - face + background (2-3 seconds)"""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        original_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Apply enhancement
        enhanced = SimpleRetouchFilters.full_retouch(original_image)
        
        # Create comparison
        comparison = SimpleRetouchFilters.create_comparison(original_image, enhanced)
        
        # Generate filenames
        base_id = str(uuid.uuid4())
        original_filename = f"{base_id}_original.jpg"
        enhanced_filename = f"{base_id}_enhanced.jpg"
        comparison_filename = f"{base_id}_comparison.jpg"
        
        # Save all images
        original_path = os.path.join(OUTPUT_DIR, original_filename)
        enhanced_path = os.path.join(OUTPUT_DIR, enhanced_filename)
        comparison_path = os.path.join(OUTPUT_DIR, comparison_filename)
        
        cv2.imwrite(original_path, original_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(enhanced_path, enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(comparison_path, comparison, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        return JSONResponse({
            "status": "success",
            "original_file": original_path,
            "enhanced_file": enhanced_path,
            "comparison_file": comparison_path
        })
    
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)})
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)