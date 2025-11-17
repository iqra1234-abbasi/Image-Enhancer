
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
from rembg import remove
import os
import io
import uuid
import base64
import re
import time

app = FastAPI(title="Professional Background Remover REST API")

# ✅ Load local rembg model
os.environ['REMBG_MODEL_DIR'] = r"D:/IMAGE_ENHANCER/u2net.onnx"

# ✅ Output directory
OUTPUT_DIR = os.path.abspath("output_images")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ✅ Named color support
NAMED_COLORS = {
    "red": "#FF0000",
    "blue": "#0000FF",
    "black": "#000000",
    "white": "#FFFFFF",
    "orange": "#FFA500",
    "pink": "#FFC0CB",
    "green": "#008000"
}

# ✅ Allowed image formats
ALLOWED_FORMATS = ["PNG", "JPEG", "JPG", "WEBP"]

# ✅ Helper: Convert image to base64
def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# ✅ Helper: Validate HEX color
def is_valid_hex_color(value: str):
    if not value:
        return False
    if re.fullmatch(r"#?[0-9A-Fa-f]{6}", value):
        return True
    return False

# ✅ Helper: Get RGB from HEX
def hex_to_rgb(value: str):
    value = value.lstrip("#")
    return tuple(int(value[i:i+2], 16) for i in (0, 2, 4))

@app.post("/remove-background/")
async def remove_background(
    image: UploadFile = File(..., description="Input image file"),
    bg_color: str = Form(None, description="HEX color (#FF0000) or named color (red, blue, etc.)"),
    bg_image: UploadFile = File(None, description="Optional custom background image"),
    return_base64: bool = Form(False, description="Return Base64 encoded images")
):
    start_time = time.time()
    try:
        # ✅ Validate uploaded image type
        input_img = Image.open(io.BytesIO(await image.read()))
        if input_img.format not in ALLOWED_FORMATS:
            return JSONResponse(status_code=400, content={"error": f"Unsupported image format. Allowed: {ALLOWED_FORMATS}"})
        input_img = input_img.convert("RGBA")

        # ✅ Remove background
        foreground = remove(input_img)
        file_id = str(uuid.uuid4())

        # ✅ Transparent output
        transparent_path = os.path.join(OUTPUT_DIR, f"{file_id}_transparent.png")
        foreground.save(transparent_path)

        solid_path = None
        custom_path = None

        # ✅ Determine background color
        if bg_color:
            bg_color_lower = bg_color.lower()
            if bg_color_lower in NAMED_COLORS:
                bg_color = NAMED_COLORS[bg_color_lower]

            if not is_valid_hex_color(bg_color):
                return JSONResponse(status_code=400, content={"error": f"Invalid HEX color: {bg_color}"})

            rgb_color = hex_to_rgb(bg_color)
            solid_bg = Image.new("RGBA", foreground.size, rgb_color + (255,))
            solid_composite = Image.alpha_composite(solid_bg, foreground)
            solid_path = os.path.join(OUTPUT_DIR, f"{file_id}_solid.png")
            solid_composite.save(solid_path)

        # ✅ Custom background image
        if bg_image and bg_image.filename:
            bg_img = Image.open(io.BytesIO(await bg_image.read())).convert("RGBA").resize(foreground.size)
            custom_composite = Image.alpha_composite(bg_img, foreground)
            custom_path = os.path.join(OUTPUT_DIR, f"{file_id}_custom.png")
            custom_composite.save(custom_path)

        # ✅ Build response
        response_data = {
            "message": "Success",
            "original_image": {
                "filename": image.filename,
                "format": input_img.format,
                "size": input_img.size
            },
            "transparent_image": os.path.abspath(transparent_path),
            "solid_background_image": os.path.abspath(solid_path) if solid_path else None,
            "custom_background_image": os.path.abspath(custom_path) if custom_path else None,
            "processing_time_seconds": round(time.time() - start_time, 2)
        }

        # ✅ Add Base64 if requested
        if return_base64:
            response_data["transparent_image_base64"] = image_to_base64(transparent_path)
            if solid_path:
                response_data["solid_background_image_base64"] = image_to_base64(solid_path)
            if custom_path:
                response_data["custom_background_image_base64"] = image_to_base64(custom_path)

        return JSONResponse(content=response_data)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/")
def root():
    return {
        "message": "Use POST /remove-background/ to test background removal.",
        "fields": {
            "image": "Upload an image file",
            "bg_color": "Optional HEX color (#FF0000) or named color (red, blue, etc.)",
            "bg_image": "Optional background image",
            "return_base64": "Optional boolean, if true returns Base64 strings for images"
        }
    }
