from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
import io
import os
import uuid
from enum import Enum
from typing import List, Optional
from datetime import datetime

app = FastAPI(title="Layout Generator API", version="2.0.0")

# Create directories for storing images
OUTPUT_DIR = "generated_layouts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Mount static files to serve images
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

class LayoutType(str, Enum):
    LAYOUT_1 = "layout_1"  # 2 vertical sections
    LAYOUT_2 = "layout_2"  # 4 squares grid
    LAYOUT_3 = "layout_3"  # 3 sections with circle
    LAYOUT_4 = "layout_4"  # 3 horizontal bars
    LAYOUT_5 = "layout_5"  # diagonal split
    LAYOUT_6 = "layout_6"  # 3 vertical sections
    LAYOUT_7 = "layout_7"  # 2 sections (left large, right split)
    LAYOUT_8 = "layout_8"  # 6 sections with circular image
    LAYOUT_9 = "layout_9"  # 2x2 grid variant
    LAYOUT_10 = "layout_10" # 4 sections with circle and lines
    LAYOUT_11 = "layout_11" # 4 equal squares
    LAYOUT_12 = "layout_12" # 2 sections with circle (top left)
    LAYOUT_13 = "layout_13" # 2 sections (right large, left split)
    LAYOUT_14 = "layout_14" # 3 sections (left split)

def create_layout_1(images: List[Image.Image], size: tuple) -> Image.Image:
    """2 vertical sections"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Left section
    left = images[0].resize((w//2 - 5, h - 10))
    canvas.paste(left, (5, 5))
    
    # Right section
    right = images[1 % len(images)].resize((w//2 - 5, h - 10))
    canvas.paste(right, (w//2 + 5, 5))
    
    return canvas

def create_layout_2(images: List[Image.Image], size: tuple) -> Image.Image:
    """4 sections grid - asymmetric"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Left column split (upper larger, lower smaller)
    left_upper_height = int(h * 0.6)
    left_lower_height = h - left_upper_height - 15
    
    # Right column split (upper smaller, lower larger)
    right_upper_height = int(h * 0.4)
    right_lower_height = h - right_upper_height - 15
    
    # Left upper (larger)
    img = images[0].resize((w//2 - 5, left_upper_height))
    canvas.paste(img, (5, 5))
    
    # Left lower (smaller)
    img = images[1 % len(images)].resize((w//2 - 5, left_lower_height))
    canvas.paste(img, (5, left_upper_height + 10))
    
    # Right upper (smaller)
    img = images[2 % len(images)].resize((w//2 - 5, right_upper_height))
    canvas.paste(img, (w//2 + 5, 5))
    
    # Right lower (larger)
    img = images[3 % len(images)].resize((w//2 - 5, right_lower_height))
    canvas.paste(img, (w//2 + 5, right_upper_height + 10))
    
    return canvas

def create_layout_3(images: List[Image.Image], size: tuple) -> Image.Image:
    """3 sections with circle"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Top left small
    top_left = images[0].resize((w//2 - 5, h//2 - 5))
    canvas.paste(top_left, (5, 5))
    
    # Right section
    right = images[1 % len(images)].resize((w//2 - 5, h - 10))
    canvas.paste(right, (w//2 + 5, 5))
    
    # Bottom left with circle overlay
    bottom_left = images[2 % len(images)].resize((w//2 - 5, h//2 - 5))
    canvas.paste(bottom_left, (5, h//2 + 5))
    
    # Draw circle
    draw = ImageDraw.Draw(canvas)
    circle_radius = min(w, h) // 8
    circle_center = (w//4, 3*h//4)
    draw.ellipse([
        circle_center[0] - circle_radius, 
        circle_center[1] - circle_radius,
        circle_center[0] + circle_radius, 
        circle_center[1] + circle_radius
    ], outline='white', width=3)
    
    return canvas

def create_layout_4(images: List[Image.Image], size: tuple) -> Image.Image:
    """3 horizontal bars"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    bar_height = (h - 20) // 3
    
    for i in range(3):
        img = images[i % len(images)]
        bar = img.resize((w - 10, bar_height))
        canvas.paste(bar, (5, 5 + i * (bar_height + 5)))
    
    return canvas

def create_layout_5(images: List[Image.Image], size: tuple) -> Image.Image:
    """Diagonal split"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Create two versions of the image
    img1 = images[0].resize((w - 10, h - 10))
    img2 = images[1 % len(images)].resize((w - 10, h - 10))
    
    # Create mask for diagonal split
    mask = Image.new('L', (w - 10, h - 10), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon([(0, 0), (w - 10, h - 10), (0, h - 10)], fill=255)
    
    # Composite the images
    canvas.paste(img1, (5, 5))
    canvas.paste(img2, (5, 5), mask)
    
    # Draw diagonal line
    draw = ImageDraw.Draw(canvas)
    draw.line([(5, 5), (w - 5, h - 5)], fill='white', width=3)
    
    return canvas

def create_layout_6(images: List[Image.Image], size: tuple) -> Image.Image:
    """3 vertical sections"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    section_width = (w - 20) // 3
    
    for i in range(3):
        img = images[i % len(images)]
        section = img.resize((section_width, h - 10))
        canvas.paste(section, (5 + i * (section_width + 5), 5))
    
    return canvas

def create_layout_7(images: List[Image.Image], size: tuple) -> Image.Image:
    """2 sections (left large, right split)"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Left large section
    left = images[0].resize((2*w//3 - 5, h - 10))
    canvas.paste(left, (5, 5))
    
    # Right top
    right_top = images[1 % len(images)].resize((w//3 - 10, h//2 - 5))
    canvas.paste(right_top, (2*w//3 + 5, 5))
    
    # Right bottom
    right_bottom = images[2 % len(images)].resize((w//3 - 10, h//2 - 5))
    canvas.paste(right_bottom, (2*w//3 + 5, h//2 + 5))
    
    return canvas

def create_layout_8(images: List[Image.Image], size: tuple) -> Image.Image:
    """6 sections with circle - 3 equal columns on top, 2 sections on bottom, circle with image in 66.7% block"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Calculate dimensions
    col_width = (w - 20) // 3
    top_height = h // 2 - 5
    bottom_left_width = w // 3 - 5
    bottom_right_width = 2 * w // 3 - 10
    bottom_height = h // 2 - 5
    
    # Top 3 equal columns (33.3% each)
    top_left = images[0].resize((col_width, top_height))
    canvas.paste(top_left, (5, 5))
    
    top_center = images[1 % len(images)].resize((col_width, top_height))
    canvas.paste(top_center, (col_width + 10, 5))
    
    top_right = images[2 % len(images)].resize((col_width, top_height))
    canvas.paste(top_right, (2 * col_width + 15, 5))
    
    # Bottom left (33.3%)
    bottom_left = images[3 % len(images)].resize((bottom_left_width, bottom_height))
    canvas.paste(bottom_left, (5, h // 2 + 5))
    
    # Bottom right (66.7%)
    bottom_right = images[4 % len(images)].resize((bottom_right_width, bottom_height))
    canvas.paste(bottom_right, (w // 3 + 5, h // 2 + 5))
    
    # Create circular image overlay in the 66.7% block
    circle_radius = min(bottom_right_width, bottom_height) // 4
    circle_center_x = w // 3 + 5 + bottom_right_width // 2
    circle_center_y = h // 2 + 5 + bottom_height // 2
    
    # Prepare circle image
    circle_img = images[5 % len(images)].resize((circle_radius * 2, circle_radius * 2))
    
    # Create circular mask
    mask = Image.new('L', (circle_radius * 2, circle_radius * 2), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse([0, 0, circle_radius * 2, circle_radius * 2], fill=255)
    
    # Paste circular image with mask
    canvas.paste(circle_img, (circle_center_x - circle_radius, circle_center_y - circle_radius), mask)
    
    # Draw white circle outline
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([
        circle_center_x - circle_radius, 
        circle_center_y - circle_radius,
        circle_center_x + circle_radius, 
        circle_center_y + circle_radius
    ], outline='white', width=4)
    
    return canvas

def create_layout_9(images: List[Image.Image], size: tuple) -> Image.Image:
    """2x2 grid variant"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    positions = [
        (5, 5, w//2 - 5, h//2 - 5),
        (w//2 + 5, 5, w//2 - 5, h//2 - 5),
        (5, h//2 + 5, w//2 - 5, h//2 - 5),
        (w//2 + 5, h//2 + 5, w//2 - 5, h//2 - 5)
    ]
    
    for idx, (x, y, width, height) in enumerate(positions):
        img = images[idx % len(images)]
        section = img.resize((width, height))
        canvas.paste(section, (x, y))
    
    return canvas

def create_layout_10(images: List[Image.Image], size: tuple) -> Image.Image:
    """4 sections with central circle"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Left column (50% width)
    left_width = w // 2 - 5
    # Upper left: 66.7% of left column height
    left_upper_height = int(h * 0.667)
    # Lower left: 33.3% of left column height
    left_lower_height = h - left_upper_height - 15
    
    # Right column (50% width)
    right_width = w // 2 - 5
    right_x = w // 2 + 5
    # Upper right: 33.3% of right column height
    right_upper_height = int(h * 0.333)
    # Lower right: 66.7% of right column height
    right_lower_height = h - right_upper_height - 15
    
    # Calculate circle position
    circle_radius = min(w, h) // 8
    circle_center_x = w // 2
    circle_center_y = h // 2
    
    # Paste images
    # Upper left (66.7%)
    upper_left = images[0].resize((left_width, left_upper_height))
    canvas.paste(upper_left, (5, 5))
    
    # Lower left (33.3%)
    lower_left = images[1 % len(images)].resize((left_width, left_lower_height))
    canvas.paste(lower_left, (5, left_upper_height + 10))
    
    # Upper right (33.3%)
    upper_right = images[2 % len(images)].resize((right_width, right_upper_height))
    canvas.paste(upper_right, (right_x, 5))
    
    # Lower right (66.7%)
    lower_right = images[3 % len(images)].resize((right_width, right_lower_height))
    canvas.paste(lower_right, (right_x, right_upper_height + 10))
    
    # Create circular image in center
    # Prepare circle image
    circle_img = images[4 % len(images)].resize((circle_radius * 2, circle_radius * 2))
    
    # Create circular mask
    mask = Image.new('L', (circle_radius * 2, circle_radius * 2), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse([0, 0, circle_radius * 2, circle_radius * 2], fill=255)
    
    # Paste circular image with mask
    canvas.paste(circle_img, (circle_center_x - circle_radius, circle_center_y - circle_radius), mask)
    
    # Draw white circle outline
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([
        circle_center_x - circle_radius, 
        circle_center_y - circle_radius,
        circle_center_x + circle_radius, 
        circle_center_y + circle_radius
    ], outline='white', width=4)
    
    return canvas

def create_layout_11(images: List[Image.Image], size: tuple) -> Image.Image:
    """4 equal squares"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    square_size_w = (w - 15) // 2
    square_size_h = (h - 15) // 2
    
    positions = [
        (5, 5),
        (square_size_w + 10, 5),
        (5, square_size_h + 10),
        (square_size_w + 10, square_size_h + 10)
    ]
    
    for idx, (x, y) in enumerate(positions):
        img = images[idx % len(images)]
        section = img.resize((square_size_w, square_size_h))
        canvas.paste(section, (x, y))
    
    return canvas

def create_layout_12(images: List[Image.Image], size: tuple) -> Image.Image:
    """2 sections with circle (top left)"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Top left with circle
    top_left = images[0].resize((w//2 - 5, h//2 - 5))
    canvas.paste(top_left, (5, 5))
    
    # Top right
    top_right = images[1 % len(images)].resize((w//2 - 5, h//2 - 5))
    canvas.paste(top_right, (w//2 + 5, 5))
    
    # Bottom
    bottom = images[2 % len(images)].resize((w - 10, h//2 - 5))
    canvas.paste(bottom, (5, h//2 + 5))
    
    # Draw circle
    draw = ImageDraw.Draw(canvas)
    circle_radius = min(w, h) // 10
    circle_center = (w//4, h//4)
    draw.ellipse([
        circle_center[0] - circle_radius, 
        circle_center[1] - circle_radius,
        circle_center[0] + circle_radius, 
        circle_center[1] + circle_radius
    ], outline='white', width=3)
    
    return canvas

def create_layout_13(images: List[Image.Image], size: tuple) -> Image.Image:
    """2 sections (right large, left split)"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Left top
    left_top = images[0].resize((w//3 - 5, h//2 - 5))
    canvas.paste(left_top, (5, 5))
    
    # Left bottom
    left_bottom = images[1 % len(images)].resize((w//3 - 5, h//2 - 5))
    canvas.paste(left_bottom, (5, h//2 + 5))
    
    # Right large section
    right = images[2 % len(images)].resize((2*w//3 - 10, h - 10))
    canvas.paste(right, (w//3 + 5, 5))
    
    return canvas

def create_layout_14(images: List[Image.Image], size: tuple) -> Image.Image:
    """Asymmetric 2-column layout - left (80% top, 20% bottom), right (20% top, 80% bottom)"""
    canvas = Image.new('RGB', size, 'white')
    w, h = size
    
    # Left column - upper 80%
    left_upper_height = int(h * 0.8)
    left_upper = images[0].resize((w//2 - 5, left_upper_height))
    canvas.paste(left_upper, (5, 5))
    
    # Left column - lower 20%
    left_lower_height = h - left_upper_height - 15
    left_lower = images[1 % len(images)].resize((w//2 - 5, left_lower_height))
    canvas.paste(left_lower, (5, left_upper_height + 10))
    
    # Right column - upper 20%
    right_upper_height = int(h * 0.2)
    right_upper = images[2 % len(images)].resize((w//2 - 5, right_upper_height))
    canvas.paste(right_upper, (w//2 + 5, 5))
    
    # Right column - lower 80%
    right_lower_height = h - right_upper_height - 15
    right_lower = images[3 % len(images)].resize((w//2 - 5, right_lower_height))
    canvas.paste(right_lower, (w//2 + 5, right_upper_height + 10))
    
    return canvas
@app.get("/layout-info/{layout_type}")
def get_layout_info(layout_type: LayoutType):
    """Get detailed information about a specific layout"""
    layout_details = {
        LayoutType.LAYOUT_1: {"sections": 2, "description": "2 vertical sections", "best_with": "2 images"},
        LayoutType.LAYOUT_2: {"sections": 4, "description": "4 squares grid", "best_with": "4 images"},
        LayoutType.LAYOUT_3: {"sections": 3, "description": "3 sections with circle", "best_with": "3 images"},
        LayoutType.LAYOUT_4: {"sections": 3, "description": "3 horizontal bars", "best_with": "3 images"},
        LayoutType.LAYOUT_5: {"sections": 2, "description": "Diagonal split", "best_with": "2 images"},
        LayoutType.LAYOUT_6: {"sections": 3, "description": "3 vertical sections", "best_with": "3 images"},
        LayoutType.LAYOUT_7: {"sections": 3, "description": "Left large, right split", "best_with": "3 images"},
        LayoutType.LAYOUT_8: {"sections": 6, "description": "6 sections - 3 equal top columns, 2 bottom sections, circular image in 66.7% block", "best_with": "6 images"},
        LayoutType.LAYOUT_9: {"sections": 4, "description": "2x2 grid", "best_with": "4 images"},
        LayoutType.LAYOUT_10: {"sections": 5, "description": "Asymmetric 4-quadrant with central circle - left (66.7%, 33.3%), right (33.3%, 66.7%)", "best_with": "5 images"},
        LayoutType.LAYOUT_11: {"sections": 4, "description": "4 equal squares", "best_with": "4 images"},
        LayoutType.LAYOUT_12: {"sections": 3, "description": "3 sections with circle (top left)", "best_with": "3 images"},
        LayoutType.LAYOUT_13: {"sections": 3, "description": "Right large, left split", "best_with": "3 images"},
        LayoutType.LAYOUT_14: {"sections": 4, "description": "Left large, right 3 sections", "best_with": "4 images"}
    }
    return layout_details[layout_type]

@app.post("/generate")
async def generate_layout(
    images: List[UploadFile] = File(..., description="Multiple image files to process"),
    layout: LayoutType = Form(..., description="Layout type to apply"),
    width: Optional[int] = Form(800, description="Output width in pixels"),
    height: Optional[int] = Form(800, description="Output height in pixels")
):
    """
    Generate a layout from multiple uploaded images and save to disk
    
    Parameters:
    - images: List of image files (JPEG, PNG, etc.) - minimum 1, recommended varies by layout
    - layout: Layout type (layout_1 through layout_14)
    - width: Output width (default: 800, range: 100-4000)
    - height: Output height (default: 800, range: 100-4000)
    
    Returns:
    - JSON with file path, URL, and metadata
    """
    try:
        # Validate we have at least one image
        if not images or len(images) == 0:
            raise HTTPException(status_code=400, detail="At least one image is required")
        
        # Read and open all images
        image_objects = []
        for img_file in images:
            contents = await img_file.read()
            img = Image.open(io.BytesIO(contents))
            img = img.convert('RGB')
            image_objects.append(img)
        
        # Validate dimensions
        if width < 100 or width > 4000 or height < 100 or height > 4000:
            raise HTTPException(status_code=400, detail="Width and height must be between 100 and 4000 pixels")
        
        size = (width, height)
        
        # Apply the selected layout
        layout_functions = {
            LayoutType.LAYOUT_1: create_layout_1,
            LayoutType.LAYOUT_2: create_layout_2,
            LayoutType.LAYOUT_3: create_layout_3,
            LayoutType.LAYOUT_4: create_layout_4,
            LayoutType.LAYOUT_5: create_layout_5,
            LayoutType.LAYOUT_6: create_layout_6,
            LayoutType.LAYOUT_7: create_layout_7,
            LayoutType.LAYOUT_8: create_layout_8,
            LayoutType.LAYOUT_9: create_layout_9,
            LayoutType.LAYOUT_10: create_layout_10,
            LayoutType.LAYOUT_11: create_layout_11,
            LayoutType.LAYOUT_12: create_layout_12,
            LayoutType.LAYOUT_13: create_layout_13,
            LayoutType.LAYOUT_14: create_layout_14,
        }
        
        result_image = layout_functions[layout](image_objects, size)
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"layout_{layout.value}_{timestamp}_{unique_id}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        # Save the image
        result_image.save(filepath, format='PNG')
        
        # Get file size
        file_size = os.path.getsize(filepath)
        
        # Return JSON response with file location
        return JSONResponse(content={
            "success": True,
            "message": "Layout generated successfully",
            "data": {
                "filename": filename,
                "filepath": filepath,
                "url": f"/outputs/{filename}",
                "layout_type": layout.value,
                "dimensions": {
                    "width": width,
                    "height": height
                },
                "images_used": len(image_objects),
                "file_size_bytes": file_size,
                "timestamp": timestamp
            }
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing images: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)