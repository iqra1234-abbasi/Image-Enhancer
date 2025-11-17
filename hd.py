'''''
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import shutil
import uuid
import cv2
import numpy as np

app = FastAPI(title="Image Upscaling API", version="1.0.0")

UPLOAD_DIR = Path("uploads")
PROCESSED_DIR = Path("processed")

UPLOAD_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def validate_image(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS

def enhance_image(img: np.ndarray, level: str = "medium") -> np.ndarray:
    if level == "light":
        sharpness_factor = 1.2
        contrast_factor = 1.1
        saturation_factor = 1.05
    elif level == "medium":
        sharpness_factor = 1.3
        contrast_factor = 1.15
        saturation_factor = 1.1
    else:
        sharpness_factor = 1.4
        contrast_factor = 1.2
        saturation_factor = 1.15
    
    img_float = img.astype(np.float32)
    img_float = img_float * contrast_factor
    img_float = np.clip(img_float, 0, 255)
    img = img_float.astype(np.uint8)
    
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]]) * (sharpness_factor - 1) / 8
    kernel[1, 1] = 1 + (sharpness_factor - 1)
    img = cv2.filter2D(img, -1, kernel)
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = hsv[:, :, 1] * saturation_factor
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    return img

def upscale_hd(input_path: str, output_path: str, target_size: tuple):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")
    
    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_enhanced = enhance_image(img_resized, level="light")
    
    cv2.imwrite(output_path, img_enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])

def upscale_2k(input_path: str, output_path: str, target_size: tuple):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")
    
    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_enhanced = enhance_image(img_resized, level="medium")
    
    img_denoised = cv2.fastNlMeansDenoisingColored(img_enhanced, None, 3, 3, 7, 21)
    
    kernel = np.array([[0, -1, 0],
                      [-1, 5, -1],
                      [0, -1, 0]])
    img_sharpened = cv2.filter2D(img_denoised, -1, kernel)
    
    cv2.imwrite(output_path, img_sharpened, [cv2.IMWRITE_JPEG_QUALITY, 98])

def upscale_4k(input_path: str, output_path: str, target_size: tuple):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")
    
    height, width = img.shape[:2]
    intermediate_size = (
        (width + target_size[0]) // 2,
        (height + target_size[1]) // 2
    )
    img_intermediate = cv2.resize(img, intermediate_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_resized = cv2.resize(img_intermediate, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_enhanced = enhance_image(img_resized, level="high")
    
    img_denoised = cv2.fastNlMeansDenoisingColored(img_enhanced, None, 5, 5, 7, 21)
    
    img_bilateral = cv2.bilateralFilter(img_denoised, 5, 50, 50)
    
    kernel_sharpen = np.array([[-1, -1, -1],
                               [-1,  9, -1],
                               [-1, -1, -1]])
    img_sharpened = cv2.filter2D(img_bilateral, -1, kernel_sharpen)
    
    lab = cv2.cvtColor(img_sharpened, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge([l_enhanced, a, b])
    img_final = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    cv2.imwrite(output_path, img_final, [cv2.IMWRITE_JPEG_QUALITY, 100])

@app.get("/")
async def root():
    return {
        "message": "Image Upscaling API",
        "endpoints": {
            "POST /upload": "Upload an image",
            "POST /upscale/hd": "Upscale to HD (1280×720)",
            "POST /upscale/2k": "Upscale to 2K (2560×1440)",
            "POST /upscale/4k": "Upscale to 4K (3840×2160)"
        }
    }

@app.post("/upload")
def upload_image(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    if not validate_image(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    try:
        file_ext = Path(file.filename).suffix
        unique_filename = f"{uuid.uuid4()}{file_ext}"
        file_path = UPLOAD_DIR / unique_filename
        
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return JSONResponse(
            status_code=200,
            content={
                "message": "Image uploaded successfully",
                "filename": unique_filename,
                "location": str(file_path)
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/upscale/hd")
def upscale_hd_endpoint(file: UploadFile = File(...)):
    return process_image(file, "hd", (1280, 720))

@app.post("/upscale/2k")
def upscale_2k_endpoint(file: UploadFile = File(...)):
    return process_image(file, "2k", (2560, 1440))

@app.post("/upscale/4k")
def upscale_4k_endpoint(file: UploadFile = File(...)):
    return process_image(file, "4k", (3840, 2160))

def process_image(file: UploadFile, quality: str, target_size: tuple):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    if not validate_image(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    input_path = None
    try:
        file_ext = Path(file.filename).suffix
        input_filename = f"temp_{uuid.uuid4()}{file_ext}"
        input_path = UPLOAD_DIR / input_filename
        
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        output_filename = f"{quality}_{uuid.uuid4()}{file_ext}"
        output_path = PROCESSED_DIR / output_filename
        
        if quality == "hd":
            upscale_hd(str(input_path), str(output_path), target_size)
        elif quality == "2k":
            upscale_2k(str(input_path), str(output_path), target_size)
        elif quality == "4k":
            upscale_4k(str(input_path), str(output_path), target_size)
        
        input_path.unlink()
        
        return JSONResponse(
            status_code=200,
            content={
                "message": f"Image upscaled to {quality.upper()} successfully",
                "quality": quality,
                "resolution": f"{target_size[0]}×{target_size[1]}",
                "original_filename": file.filename,
                "processed_filename": output_filename,
                "location": str(output_path)
            }
        )
    except Exception as e:
        if input_path and input_path.exists():
            input_path.unlink()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
'''''
'''''
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import shutil
import uuid
import cv2
import numpy as np

app = FastAPI(title="Image Upscaling API", version="1.0.0")

UPLOAD_DIR = Path("uploads")
PROCESSED_DIR = Path("processed")
MODELS_DIR = Path("models")

UPLOAD_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

sr_models = {}

def load_sr_models():
    global sr_models
    
    try:
        sr_fsrcnn_x2 = cv2.dnn_superres.DnnSuperResImpl_create()
        sr_fsrcnn_x2.readModel(str(MODELS_DIR / "FSRCNN_x2.pb"))
        sr_fsrcnn_x2.setModel("fsrcnn", 2)
        sr_models['fsrcnn_x2'] = sr_fsrcnn_x2
        
        sr_fsrcnn_x3 = cv2.dnn_superres.DnnSuperResImpl_create()
        sr_fsrcnn_x3.readModel(str(MODELS_DIR / "FSRCNN_x3.pb"))
        sr_fsrcnn_x3.setModel("fsrcnn", 3)
        sr_models['fsrcnn_x3'] = sr_fsrcnn_x3
        
        sr_edsr_x4 = cv2.dnn_superres.DnnSuperResImpl_create()
        sr_edsr_x4.readModel(str(MODELS_DIR / "EDSR_x4.pb"))
        sr_edsr_x4.setModel("edsr", 4)
        sr_models['edsr_x4'] = sr_edsr_x4
        
        print("Super-resolution models loaded successfully")
    except Exception as e:
        print(f"Warning: Failed to load SR models: {e}")
        print("Falling back to traditional upscaling")

load_sr_models()

def validate_image(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS

def get_write_params(output_path: str):
    ext = Path(output_path).suffix.lower()
    if ext in ['.jpg', '.jpeg']:
        return [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == '.png':
        return [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext == '.webp':
        return [cv2.IMWRITE_WEBP_QUALITY, 95]
    else:
        return []

def apply_light_enhancement(img: np.ndarray) -> np.ndarray:
    img_denoised = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21)
    
    kernel = np.array([[0, -0.5, 0],
                      [-0.5, 3, -0.5],
                      [0, -0.5, 0]])
    img_sharpened = cv2.filter2D(img_denoised, -1, kernel)
    
    return img_sharpened

def upscale_hd(input_path: str, output_path: str, target_size: tuple):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")
    
    if 'fsrcnn_x2' in sr_models:
        img_upscaled = sr_models['fsrcnn_x2'].upsample(img)
        
        if img_upscaled.shape[1] != target_size[0] or img_upscaled.shape[0] != target_size[1]:
            img_upscaled = cv2.resize(img_upscaled, target_size, interpolation=cv2.INTER_LANCZOS4)
    else:
        img_upscaled = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_final = apply_light_enhancement(img_upscaled)
    
    write_params = get_write_params(output_path)
    success = cv2.imwrite(output_path, img_final, write_params)
    if not success:
        raise ValueError(f"Failed to write image to {output_path}")

def upscale_2k(input_path: str, output_path: str, target_size: tuple):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")
    
    if 'fsrcnn_x3' in sr_models:
        img_upscaled = sr_models['fsrcnn_x3'].upsample(img)
        
        if img_upscaled.shape[1] != target_size[0] or img_upscaled.shape[0] != target_size[1]:
            img_upscaled = cv2.resize(img_upscaled, target_size, interpolation=cv2.INTER_LANCZOS4)
    else:
        img_upscaled = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_denoised = cv2.fastNlMeansDenoisingColored(img_upscaled, None, 4, 4, 7, 21)
    
    kernel = np.array([[0, -1, 0],
                      [-1, 5, -1],
                      [0, -1, 0]])
    img_sharpened = cv2.filter2D(img_denoised, -1, kernel)
    
    write_params = get_write_params(output_path)
    success = cv2.imwrite(output_path, img_sharpened, write_params)
    if not success:
        raise ValueError(f"Failed to write image to {output_path}")

def upscale_4k(input_path: str, output_path: str, target_size: tuple):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")
    
    if 'edsr_x4' in sr_models:
        img_upscaled = sr_models['edsr_x4'].upsample(img)
        
        if img_upscaled.shape[1] != target_size[0] or img_upscaled.shape[0] != target_size[1]:
            img_upscaled = cv2.resize(img_upscaled, target_size, interpolation=cv2.INTER_LANCZOS4)
    else:
        height, width = img.shape[:2]
        intermediate_size = (
            (width + target_size[0]) // 2,
            (height + target_size[1]) // 2
        )
        img_intermediate = cv2.resize(img, intermediate_size, interpolation=cv2.INTER_LANCZOS4)
        img_upscaled = cv2.resize(img_intermediate, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    img_denoised = cv2.fastNlMeansDenoisingColored(img_upscaled, None, 5, 5, 7, 21)
    
    img_bilateral = cv2.bilateralFilter(img_denoised, 5, 50, 50)
    
    lab = cv2.cvtColor(img_bilateral, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge([l_enhanced, a, b])
    img_enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    kernel_sharpen = np.array([[-1, -1, -1],
                               [-1,  9, -1],
                               [-1, -1, -1]])
    img_final = cv2.filter2D(img_enhanced, -1, kernel_sharpen)
    
    write_params = get_write_params(output_path)
    success = cv2.imwrite(output_path, img_final, write_params)
    if not success:
        raise ValueError(f"Failed to write image to {output_path}")

@app.get("/")
async def root():
    return {
        "message": "Image Upscaling API with Deep Learning Models",
        "models": {
            "HD": "FSRCNN x2 (Fast Super-Resolution CNN)",
            "2K": "FSRCNN x3 (Fast Super-Resolution CNN)",
            "4K": "EDSR x4 (Enhanced Deep Super-Resolution)"
        },
        "endpoints": {
            "POST /upload": "Upload an image",
            "POST /upscale/hd": "Upscale to HD (1280×720) using FSRCNN",
            "POST /upscale/2k": "Upscale to 2K (2560×1440) using FSRCNN",
            "POST /upscale/4k": "Upscale to 4K (3840×2160) using EDSR"
        }
    }

@app.post("/upload")
def upload_image(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    if not validate_image(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    try:
        file_ext = Path(file.filename).suffix
        unique_filename = f"{uuid.uuid4()}{file_ext}"
        file_path = UPLOAD_DIR / unique_filename
        
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return JSONResponse(
            status_code=200,
            content={
                "message": "Image uploaded successfully",
                "filename": unique_filename,
                "location": str(file_path)
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/upscale/hd")
def upscale_hd_endpoint(file: UploadFile = File(...)):
    return process_image(file, "hd", (1280, 720))

@app.post("/upscale/2k")
def upscale_2k_endpoint(file: UploadFile = File(...)):
    return process_image(file, "2k", (2560, 1440))

@app.post("/upscale/4k")
def upscale_4k_endpoint(file: UploadFile = File(...)):
    return process_image(file, "4k", (3840, 2160))

def process_image(file: UploadFile, quality: str, target_size: tuple):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    if not validate_image(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    input_path = None
    try:
        file_ext = Path(file.filename).suffix
        input_filename = f"temp_{uuid.uuid4()}{file_ext}"
        input_path = UPLOAD_DIR / input_filename
        
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        output_filename = f"{quality}_{uuid.uuid4()}{file_ext}"
        output_path = PROCESSED_DIR / output_filename
        
        if quality == "hd":
            upscale_hd(str(input_path), str(output_path), target_size)
        elif quality == "2k":
            upscale_2k(str(input_path), str(output_path), target_size)
        elif quality == "4k":
            upscale_4k(str(input_path), str(output_path), target_size)
        
        input_path.unlink()
        
        return JSONResponse(
            status_code=200,
            content={
                "message": f"Image upscaled to {quality.upper()} successfully",
                "quality": quality,
                "resolution": f"{target_size[0]}×{target_size[1]}",
                "model_used": "FSRCNN x2" if quality == "hd" else "FSRCNN x3" if quality == "2k" else "EDSR x4",
                "original_filename": file.filename,
                "processed_filename": output_filename,
                "location": str(output_path)
            }
        )
    except Exception as e:
        if input_path and input_path.exists():
            input_path.unlink()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/health")
async def health_check():
    models_loaded = len(sr_models)
    return {
        "status": "healthy",
        "models_loaded": models_loaded,
        "models_available": list(sr_models.keys())
    }
'''
'''
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
import io
import numpy as np
import onnxruntime as ort
from PIL import Image

app = FastAPI()

# ----- CONFIG -----
MODEL_PATH = "C:/Users/user/Downloads/Real-ESRGAN-x4plus.onnx"
TILE_SIZE = 64  # model expects multiples of 64

# ----- HELPER FUNCTIONS -----
def pad_to_multiple(image, multiple):
    w, h = image.size
    new_w = ((w + multiple - 1) // multiple) * multiple
    new_h = ((h + multiple - 1) // multiple) * multiple
    padded_image = Image.new("RGB", (new_w, new_h))
    padded_image.paste(image, (0, 0))
    return padded_image

def image_to_tensor(image):
    img_array = np.array(image).astype(np.float32) / 255.0
    return np.transpose(img_array, (2, 0, 1))[np.newaxis, :, :, :]

def tensor_to_image(tensor):
    img_array = np.clip(tensor[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(img_array)

# Load ONNX model globally for reuse
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

# ----- API ENDPOINT -----
@app.post("/upscale/")
async def upscale_image(file: UploadFile = File(...)):
    # Read image
    img = Image.open(file.file).convert("RGB")
    
    # Pad to multiple of TILE_SIZE
    img_padded = pad_to_multiple(img, TILE_SIZE)
    
    # Convert to tensor
    input_tensor = image_to_tensor(img_padded)
    
    # Run ONNX model
    output_tensor = session.run(None, {input_name: input_tensor})[0]
    
    # Convert back to image and crop
    out_img = tensor_to_image(output_tensor)
    out_img_cropped = out_img.crop((0, 0, img.width, img.height))
    
    # Save to buffer
    buf = io.BytesIO()
    out_img_cropped.save(buf, format="PNG")
    buf.seek(0)
    
    return StreamingResponse(buf, media_type="image/png")
'''

import cv2
import numpy as np
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uuid
from typing import Optional
import shutil

app = FastAPI(title="Image Enhancer API", version="1.0")

# ----------------------------
# YOUR ORIGINAL FUNCTIONS HERE
# ----------------------------

def estimate_depth_map(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = np.abs(laplacian)
    depth = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth = cv2.GaussianBlur(depth, (31, 31), 0)
    return depth

def deblur_background(img, depth_map, intensity=1.0):
    depth_norm = depth_map.astype(np.float32) / 255.0
    blur_mask = 1.0 - depth_norm
    blur_mask = np.power(blur_mask, 2)
    blur_mask_3ch = cv2.cvtColor((blur_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    
    gaussian1 = cv2.GaussianBlur(img, (0, 0), 2)
    sharp1 = cv2.addWeighted(img, 1.5 + intensity, gaussian1, -0.5 - intensity, 0)
    
    deblurred = img.astype(np.float32)
    deblurred = deblurred * (1 - blur_mask_3ch * 0.4) + sharp1.astype(np.float32) * (blur_mask_3ch * 0.4)
    
    return np.clip(deblurred, 0, 255).astype(np.uint8)

def enhance_for_hd(img):
    result = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
    h, w = result.shape[:2]
    result = cv2.resize(result, (int(w*1.5), int(h*1.5)), interpolation=cv2.INTER_CUBIC)
    
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    result = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    
    kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
    result = cv2.filter2D(result, -1, kernel)
    
    result = cv2.resize(result, (1280, 720), interpolation=cv2.INTER_LANCZOS4)
    return result

def enhance_for_full_hd(img):
    result = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
    
    depth_map = estimate_depth_map(result)
    result = deblur_background(result, depth_map, intensity=0.6)
    
    h, w = result.shape[:2]
    result = cv2.resize(result, (w*2, h*2), interpolation=cv2.INTER_LANCZOS4)
    
    result = cv2.detailEnhance(result, sigma_s=10, sigma_r=0.15)
    
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8,8))
    l = clahe.apply(l)
    result = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    
    gaussian = cv2.GaussianBlur(result, (0, 0), 2.0)
    result = cv2.addWeighted(result, 1.5, gaussian, -0.5, 0)
    
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,1] *= 1.12
    hsv = np.clip(hsv, 0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    result = cv2.resize(result, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
    return result

def enhance_for_ultra_hd(img):
    result = cv2.fastNlMeansDenoisingColored(img, None, 8, 8, 7, 21)
    
    depth_map = estimate_depth_map(result)
    result = deblur_background(result, depth_map, intensity=0.9)
    
    h, w = result.shape[:2]
    result = cv2.resize(result, (int(w*2.2), int(h*2.2)), interpolation=cv2.INTER_LANCZOS4)
    
    result = cv2.detailEnhance(result, sigma_s=11, sigma_r=0.18)
    
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8,8))
    l = clahe.apply(l)
    result = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    
    gaussian1 = cv2.GaussianBlur(result, (0, 0), 2.0)
    result = cv2.addWeighted(result, 1.4, gaussian1, -0.4, 0)
    
    gaussian2 = cv2.GaussianBlur(result, (0, 0), 30)
    result = cv2.addWeighted(result, 1.2, gaussian2, -0.2, 0)
    
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,1] *= 1.15
    hsv[:,:,2] *= 1.04
    hsv = np.clip(hsv, 0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
    result = cv2.filter2D(result, -1, kernel)
    
    result = cv2.resize(result, (3840, 2160), interpolation=cv2.INTER_LANCZOS4)
    return result

def save_outputs(img_hd, img_full_hd, img_ultra_hd, output_folder):
    outputs = {
        "HD_1280x720.jpg": img_hd,
        "FullHD_1920x1080.jpg": img_full_hd,
        "UltraHD_3840x2160.jpg": img_ultra_hd,
    }
    
    paths = {}
    for name, image in outputs.items():
        path = os.path.join(output_folder, name)
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 98])
        paths[name] = path

    return paths

def create_comparison(img_hd, img_full_hd, img_ultra_hd, output_folder):
    target_height = 600
    
    def resize_to_height(img, h):
        ratio = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * ratio), h), interpolation=cv2.INTER_LANCZOS4)
    
    hd_resized = resize_to_height(img_hd, target_height)
    full_hd_resized = resize_to_height(img_full_hd, target_height)
    ultra_hd_resized = resize_to_height(img_ultra_hd, target_height)
    
    comparison = np.hstack([hd_resized, full_hd_resized, ultra_hd_resized])
    
    path = os.path.join(output_folder, "COMPARISON_ALL.jpg")
    cv2.imwrite(path, comparison, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path

# ----------------------------
# FASTAPI ENDPOINT
# ----------------------------

@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):

    # Create output folder with unique ID
    folder_id = str(uuid.uuid4())
    output_folder = f"output/{folder_id}"
    os.makedirs(output_folder, exist_ok=True)

    # Save uploaded file temporarily
    temp_path = f"{output_folder}/input.jpg"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Read image
    img = cv2.imread(temp_path)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    # Resize for processing
    max_dim = 1200
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

    # Process 3 versions
    img_hd = enhance_for_hd(img.copy())
    img_full_hd = enhance_for_full_hd(img.copy())
    img_ultra_hd = enhance_for_ultra_hd(img.copy())

    # Save results
    saved_paths = save_outputs(img_hd, img_full_hd, img_ultra_hd, output_folder)

    # Save comparison
    comparison_path = create_comparison(img_hd, img_full_hd, img_ultra_hd, output_folder)

    return {
        "success": True,
        "folder_id": folder_id,
        "output_folder": output_folder,
        "files": {
            "HD": saved_paths["HD_1280x720.jpg"],
            "FullHD": saved_paths["FullHD_1920x1080.jpg"],
            "UltraHD": saved_paths["UltraHD_3840x2160.jpg"],
            "Comparison": comparison_path
        }
    }


# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
