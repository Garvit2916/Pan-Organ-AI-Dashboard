import os
import io
import base64
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from clinical_advisory import generate_clinical_summary

# ----------------------------------------------------
# Attention-Enhanced U-Net Architecture (PyTorch)
# ----------------------------------------------------

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
           
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class DualAttentionGate(nn.Module):
    def __init__(self, channels):
        super(DualAttentionGate, self).__init__()
        self.channels = channels
        self.group_channels = channels // 2
        
        self.channel_att = ChannelAttention(self.group_channels)
        self.spatial_att = SpatialAttention(kernel_size=7)
        
    def forward(self, x):
        x1, x2 = torch.split(x, self.group_channels, dim=1)
        sa = self.spatial_att(x1)
        x1_out = x1 * sa
        ca = self.channel_att(x2)
        x2_out = x2 * ca
        return torch.cat([x1_out, x2_out], dim=1)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_prob=0.2):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob)
        )

    def forward(self, x):
        return self.conv(x)

class AttentionEnhancedUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(AttentionEnhancedUNet, self).__init__()
        self.inc = DoubleConv(in_channels, 16)
        self.down1 = nn.MaxPool2d(2)
        self.conv1 = DoubleConv(16, 32)
        self.down2 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(32, 64)
        self.down3 = nn.MaxPool2d(2)
        
        self.bottleneck = DoubleConv(64, 128)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.att1 = DualAttentionGate(64)
        self.conv_up1 = DoubleConv(192, 64)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.att2 = DualAttentionGate(32)
        self.conv_up2 = DoubleConv(96, 32)
        
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.att3 = DualAttentionGate(16)
        self.conv_up3 = DoubleConv(48, 16)
        
        self.outc = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x2 = self.conv1(x2)
        x3 = self.down2(x2)
        x3 = self.conv2(x3)
        x4 = self.down3(x3)
        
        x_bottle = self.bottleneck(x4)
        
        xu1 = self.up1(x_bottle)
        x3_att = self.att1(x3)
        x_dec1 = torch.cat([xu1, x3_att], dim=1)
        x_dec1 = self.conv_up1(x_dec1)
        
        xu2 = self.up2(x_dec1)
        x2_att = self.att2(x2)
        x_dec2 = torch.cat([xu2, x2_att], dim=1)
        x_dec2 = self.conv_up2(x_dec2)
        
        xu3 = self.up3(x_dec2)
        x1_att = self.att3(x1)
        x_dec3 = torch.cat([xu3, x1_att], dim=1)
        x_dec3 = self.conv_up3(x_dec3)
        
        logits = self.outc(x_dec3)
        return logits

# ----------------------------------------------------
# Global Model Instances (Loaded once on startup)
# ----------------------------------------------------
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
yolo_path = os.path.join(base_dir, "yolo_best.pt")
unet_path = os.path.join(base_dir, "unet_best.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading models on: {device}")

yolo_model = None
unet_model = None

try:
    if os.path.exists(yolo_path):
        yolo_model = YOLO(yolo_path)
    else:
        print(f"Warning: yolo_best.pt not found at {yolo_path}")
        
    if os.path.exists(unet_path):
        unet_model = AttentionEnhancedUNet(in_channels=1, out_channels=1)
        unet_model.load_state_dict(torch.load(unet_path, map_location=device))
        unet_model.to(device)
        unet_model.eval()
    else:
        print(f"Warning: unet_best.pth not found at {unet_path}")
except Exception as e:
    print(f"Error loading models: {e}")

# Organ mapping based on YOLO class IDs
ORGAN_MAP = {
    0: "Liver",
    1: "Lung",
    2: "Pancreas",
    3: "Colon",
    4: "Brain",
    5: "Breast"
}

ORGAN_NAME_TO_ID = {
    "liver": 0,
    "lung": 1,
    "pancreas": 2,
    "colon": 3,
    "brain": 4,
    "breast": 5
}

def predict_tumor(img_np, organ_hint=None):
    """
    Runs the inference pipeline:
    1. YOLOv8 detects bounding box & organ (with optional organ_hint prioritization).
    2. U-Net segments the tumor inside the bounding box.
    Returns dictionary with results, raw overlay for real-time opacity slider, and report metadata.
    """
    from datetime import datetime
    import random

    if yolo_model is None or unet_model is None:
        return {"error": "Models not loaded. Ensure yolo_best.pt and unet_best.pth are in the root directory."}

    # Case metadata for clinical report
    case_id = f"RAD-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000, 9999)}"
    scan_timestamp = datetime.now().strftime("%B %d, %Y - %I:%M %p")

    # Pre-processing for YOLO
    # Ensure image is RGB for YOLO
    if len(img_np.shape) == 2:
        img_rgb = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = img_np
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) # Keep a grayscale copy for U-Net
        
    # YOLO Inference
    results = yolo_model(img_rgb, conf=0.15, verbose=False)
    
    if len(results) == 0 or len(results[0].boxes) == 0:
        # Create a 1x1 transparent image for the empty state
        empty_img = Image.new('RGBA', (1, 1), (0, 0, 0, 0))
        buf = io.BytesIO()
        empty_img.save(buf, format='PNG')
        blank_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        
        advisory = generate_clinical_summary("Unknown", has_tumor=False, confidence=0.0)
        
        return {
            "status": "success",
            "organ": "Unknown (No tumor detected)",
            "confidence": 0.0,
            "has_tumor": False,
            "tumor_confidence": 0.0,
            "mask_base64": blank_b64,
            "raw_overlay_base64": blank_b64,
            "case_id": case_id,
            "scan_timestamp": scan_timestamp,
            "metrics": {
                "tumor_pixel_count": 0,
                "tumor_area_percentage": 0.0,
                "bbox": None
            },
            "clinical_advisory": advisory
        }
        
    # Choose best detection (prioritize organ_hint if provided)
    boxes = results[0].boxes
    best_box = boxes[0]
    
    if organ_hint and isinstance(organ_hint, str):
        hint_id = ORGAN_NAME_TO_ID.get(organ_hint.lower().strip())
        if hint_id is not None:
            for b in boxes:
                if int(b.cls[0].item()) == hint_id:
                    best_box = b
                    break

    class_id = int(best_box.cls[0].item())
    organ_name = ORGAN_MAP.get(class_id, "Unknown")
    confidence = float(best_box.conf[0].item())
    
    # Bounding box coordinates
    x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
    
    # Ensure coordinates are within bounds
    h, w = img_np.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    # Extract crop for U-Net
    crop_gray = img_np[y1:y2, x1:x2]
    
    # U-Net pre-processing (CLAHE + Contrast mask)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    crop_clahe = clahe.apply(crop_gray)
    
    # Resize to 128x128 for U-Net
    crop_128 = cv2.resize(crop_clahe, (128, 128), interpolation=cv2.INTER_LINEAR)
    
    # Normalize to [0, 1]
    input_tensor = torch.tensor(crop_128, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
    input_tensor = input_tensor.to(device)
    
    # U-Net Inference
    with torch.no_grad():
        logits = unet_model(input_tensor)
        probs = torch.sigmoid(logits)
        mask_128 = (probs > 0.5).squeeze().cpu().numpy().astype(np.uint8)
        
    # Resize mask back to original bounding box size
    mask_resized = cv2.resize(mask_128, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    
    # Create full-size mask
    full_mask = np.zeros_like(img_np)
    full_mask[y1:y2, x1:x2] = mask_resized
    
    # Calculate quantitative tumor metrics
    tumor_pixels = int(np.sum(full_mask))
    tumor_area_pct = round((tumor_pixels / (h * w)) * 100, 2)
    
    # 1. Create transparent raw overlay for smooth client-side opacity slider
    raw_overlay = np.zeros((h, w, 4), dtype=np.uint8)
    raw_overlay[full_mask == 1] = [255, 0, 0, 255] # Solid red on mask
    cv2.rectangle(raw_overlay, (x1, y1), (x2, y2), (0, 255, 0, 255), 2) # Neon green bbox
    
    pil_raw_overlay = Image.fromarray(raw_overlay, mode="RGBA")
    buf_raw = io.BytesIO()
    pil_raw_overlay.save(buf_raw, format="PNG")
    raw_overlay_b64 = base64.b64encode(buf_raw.getvalue()).decode("utf-8")
    
    # 2. Also create pre-blended image (50% default alpha)
    blended = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2RGBA)
    red_overlay = np.zeros_like(blended)
    red_overlay[full_mask == 1] = [255, 0, 0, 255]
    
    alpha = 0.5
    mask_area = full_mask == 1
    blended[mask_area] = cv2.addWeighted(blended, 1 - alpha, red_overlay, alpha, 0)[mask_area]
    cv2.rectangle(blended, (x1, y1), (x2, y2), (0, 255, 0, 255), 2)
    
    pil_overlay = Image.fromarray(blended, mode="RGBA")
    buffered = io.BytesIO()
    pil_overlay.save(buffered, format="PNG")
    mask_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    # Generate simple patient-friendly advisory
    advisory = generate_clinical_summary(organ_name, has_tumor=True, confidence=confidence)
    
    return {
        "status": "success",
        "organ": organ_name,
        "confidence": round(confidence, 2),
        "has_tumor": True,
        "tumor_confidence": round(confidence, 2),
        "mask_base64": mask_b64,
        "raw_overlay_base64": raw_overlay_b64,
        "case_id": case_id,
        "scan_timestamp": scan_timestamp,
        "metrics": {
            "tumor_pixel_count": tumor_pixels,
            "tumor_area_percentage": tumor_area_pct,
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": x2 - x1, "height": y2 - y1}
        },
        "clinical_advisory": advisory
    }


