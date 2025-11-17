from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import os
import uuid
from typing import Optional
from datetime import datetime
import io

app = FastAPI(title="Image Cropping API", version="1.0.0")

UPLOAD_DIR = "uploads"
CROP_RATIOS = {
    "original": None,
    "free": None,
    "full": None,
    "1:1": (1, 1),
    "9:16": (9, 16),
    "16:9": (16, 9),
    "3:2": (3, 2),
    "21:9": (21, 9),
    "4:5": (4, 5),
    "4:3": (4, 3),
}

os.makedirs(UPLOAD_DIR, exist_ok=True)


def get_crop_dimensions(img_width: int, img_height: int, ratio: tuple) -> tuple:
    if ratio is None:
        return (0, 0, img_width, img_height)
    
    ratio_width, ratio_height = ratio
    target_ratio = ratio_width / ratio_height
    current_ratio = img_width / img_height
    
    if current_ratio > target_ratio:
        new_width = int(img_height * target_ratio)
        new_height = img_height
        left = (img_width - new_width) // 2
        top = 0
        right = left + new_width
        bottom = img_height
    else:
        new_width = img_width
        new_height = int(img_width / target_ratio)
        left = 0
        top = (img_height - new_height) // 2
        right = img_width
        bottom = top + new_height
    
    return (left, top, right, bottom)


def crop_image(image: Image.Image, crop_ratio: str, custom_coords: Optional[dict] = None) -> Image.Image:
    img_width, img_height = image.size
    
    if crop_ratio == "original":
        return image
    
    if crop_ratio == "full":
        return image
    
    if crop_ratio == "free" and custom_coords:
        left = custom_coords.get("left", 0)
        top = custom_coords.get("top", 0)
        right = custom_coords.get("right", img_width)
        bottom = custom_coords.get("bottom", img_height)
        
        left = max(0, min(left, img_width))
        top = max(0, min(top, img_height))
        right = max(left, min(right, img_width))
        bottom = max(top, min(bottom, img_height))
        
        return image.crop((left, top, right, bottom))
    
    if crop_ratio not in CROP_RATIOS:
        raise ValueError(f"Invalid crop ratio: {crop_ratio}")
    
    ratio = CROP_RATIOS[crop_ratio]
    if ratio is None:
        return image
    
    crop_coords = get_crop_dimensions(img_width, img_height, ratio)
    return image.crop(crop_coords)


@app.get("/")
async def root():
    return {
        "message": "Image Cropping API",
        "available_ratios": list(CROP_RATIOS.keys()),
        "endpoints": {
            "/crop": "POST - Upload and crop an image",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/crop")
async def crop_image_endpoint(
    file: UploadFile = File(...),
    crop_ratio: str = Form(...),
    left: Optional[int] = Form(None),
    top: Optional[int] = Form(None),
    right: Optional[int] = Form(None),
    bottom: Optional[int] = Form(None)
):
    if crop_ratio not in CROP_RATIOS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid crop ratio. Available ratios: {list(CROP_RATIOS.keys())}"
        )
    
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (JPEG, PNG, WebP, etc.)"
        )
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        if image.mode in ("RGBA", "LA", "P"):
            background = Image.new("RGB", image.size, (255, 255, 255))
            if image.mode == "P":
                image = image.convert("RGBA")
            background.paste(image, mask=image.split()[-1] if image.mode in ("RGBA", "LA") else None)
            image = background
        elif image.mode != "RGB":
            image = image.convert("RGB")
        
        custom_coords = None
        if crop_ratio == "free" and any([left, top, right, bottom]):
            custom_coords = {
                "left": left or 0,
                "top": top or 0,
                "right": right or image.width,
                "bottom": bottom or image.height
            }
        
        cropped_image = crop_image(image, crop_ratio, custom_coords)
        
        ratio_dir = os.path.join(UPLOAD_DIR, crop_ratio.replace(":", "_"))
        os.makedirs(ratio_dir, exist_ok=True)
        
        unique_id = str(uuid.uuid4())
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{unique_id}.jpg"
        file_path = os.path.join(ratio_dir, filename)
        
        cropped_image.save(file_path, "JPEG", quality=95)
        
        original_size = image.size
        cropped_size = cropped_image.size
        
        return JSONResponse(content={
            "success": True,
            "message": "Image cropped successfully",
            "data": {
                "file_path": file_path,
                "filename": filename,
                "crop_ratio": crop_ratio,
                "original_size": {
                    "width": original_size[0],
                    "height": original_size[1]
                },
                "cropped_size": {
                    "width": cropped_size[0],
                    "height": cropped_size[1]
                },
                "saved_at": datetime.now().isoformat()
            }
        })
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
