from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
import nibabel as nib
import io
import base64
from PIL import Image
import numpy as np
import cv2
import os

app = FastAPI(title="Pan-Organ Tumor Detection API")

# Setup static files and templates
base_dir = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(base_dir, "static")), name="static")

samples_dir = os.path.join(os.path.dirname(base_dir), "Sample Test images")
if os.path.exists(samples_dir):
    app.mount("/samples", StaticFiles(directory=samples_dir), name="samples")

templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))

# Configure CORS so the React frontend can communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the exact React app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...), organ_hint: str = Form(None)):
    """
    Receives a medical slice (image or .nii volume), runs inference, and returns:
    - Organ Class
    - Tumor Detection Status
    - Base64 encoded original slice and segmentation mask image
    """
    if not file.filename.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.nii', '.nii.gz')):
        raise HTTPException(status_code=400, detail="Invalid file type. Upload .png, .jpg, or .nii")
    
    try:
        contents = await file.read()
        
        # Handle NIfTI volumes
        if file.filename.endswith(('.nii', '.nii.gz')):
            # Write temporarily to disk because nibabel prefers file paths
            ext = '.nii.gz' if file.filename.endswith('.nii.gz') else '.nii'
            tmp_path = os.path.join(base_dir, f"temp_upload{ext}")
            with open(tmp_path, "wb") as f:
                f.write(contents)
            
            try:
                nii_img = nib.load(tmp_path)
                vol_data = nii_img.get_fdata()
            except Exception as e:
                if "is not a gzip file" in str(e) and tmp_path.endswith('.gz'):
                    # User uploaded a file named .nii.gz but it's actually uncompressed .nii
                    import shutil
                    fallback_path = tmp_path[:-3]
                    shutil.move(tmp_path, fallback_path)
                    tmp_path = fallback_path
                    nii_img = nib.load(tmp_path)
                    vol_data = nii_img.get_fdata()
                else:
                    raise e
            
            # Extract the middle slice along the axial plane (usually axis 2)
            mid_idx = vol_data.shape[2] // 2
            slice_np = vol_data[:, :, mid_idx]
            
            # Normalize to 0-255 uint8 robustly
            slice_np = np.rot90(slice_np) # Often needs rotation to display upright
            s_min, s_max = np.percentile(slice_np, 1), np.percentile(slice_np, 99)
            slice_np = np.clip(slice_np, s_min, s_max)
            img_np = ((slice_np - s_min) / (s_max - s_min + 1e-8) * 255).astype(np.uint8)
            
            # Apply CLAHE to match training data distribution
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_np = clahe.apply(img_np)
            
            os.remove(tmp_path) # Cleanup
        else:
            # Handle standard images
            image = Image.open(io.BytesIO(contents)).convert("L")  # Convert to grayscale
            img_np = np.array(image)
        
        # Encode the processed original slice back to base64 so UI can show it if it was a .nii
        _, buffer = cv2.imencode('.png', img_np)
        original_b64 = base64.b64encode(buffer).decode('utf-8')
        
        # Import and run real inference
        from inference import predict_tumor
        result = predict_tumor(img_np, organ_hint=organ_hint)
        
        # Merge the base64 original image with the result
        result["original_base64"] = original_b64
        
        return JSONResponse(content=result)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
