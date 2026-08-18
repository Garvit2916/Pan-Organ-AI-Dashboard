# 🧬 Pan-Organ AI Clinical Dashboard
**AI-Powered Multi-Organ Tumor Localization, Segmentation & Clinical Treatment Advisory**

Originally developed as an **IBM Internship Project**, this system provides real-time, highly accurate tumor detection, pixel-level boundary segmentation, and plain-language clinical care guidance across **6 vital human organs** from CT and MRI scans.

---

## 📌 Key Highlights & Features

* 🧠 **Two-Stage Hybrid Deep Learning Framework**:
  * **Stage 1 (Localization & Classification):** Custom-trained **YOLOv8** model detects the specific organ (*Brain, Lung, Liver, Pancreas, Colon, Breast*) and localizes the suspected tumor with a bounding box.
  * **Stage 2 (Pixel-Level Segmentation):** Custom **Dual-Attention Enhanced U-Net** (Spatial + Channel Attention Gates) segments the precise tumor contour.
* 📋 **Patient-Friendly Clinical Summary**:
  * Translates complex AI findings into clear, simple language with a *"💡 In Simple Words"* explanation for patients and non-medical users.
* 👨‍⚕️ **Specialist & Doctor Directory**:
  * Recommends specific medical specialists (e.g., *Brain Tumor Specialist / Neuro-Oncologist*, *Lung Specialist / Pulmonologist*, *Breast Specialist*), clinic departments, and consultation reasons.
* 💊 **Evidence-Based Medication Guidance**:
  * Lists standard oncology treatment protocols (e.g., *Temozolomide, Pembrolizumab, Atezolizumab + Bevacizumab, FOLFOX*) with indications and helpful tips.
* 🚶 **Step-by-Step Action Plan**:
  * Provides patients with a numbered 1-2-3-4 checklist for what to do next.
* 🎚️ **Interactive Mask Opacity Slider**:
  * Real-time 0%–100% opacity slider allowing radiologists and users to compare the AI outline against underlying gray tissue.
* 📄 **Hospital Clinical Case Report Export**:
  * 1-Click print/PDF report generation complete with Case ID, timestamp, and physician review stamp.

---

## 🔬 Supported Modalities & Organs

| Organ | Imaging Modality | Target Pathology | AI Status |
| :--- | :--- | :--- | :--- |
| **Brain** | MRI (T1-CE / Axial) | Glioblastoma / Astrocytoma | ✅ Supported |
| **Lung** | CT Scan | Non-Small Cell Carcinoma / Mass | ✅ Supported |
| **Liver** | CT Scan | Hepatocellular Carcinoma (HCC) | ✅ Supported |
| **Pancreas** | CT Scan | Pancreatic Ductal Adenocarcinoma | ✅ Supported |
| **Colon** | CT Scan | Colorectal Mass / Polyp | ✅ Supported |
| **Breast** | MRI / Ultrasound | Invasive Carcinoma / Lump | ✅ Supported |

---

## 🛠️ Tech Stack

* **Deep Learning:** PyTorch, Ultralytics (YOLOv8)
* **Computer Vision:** OpenCV, PIL, NumPy (CLAHE Contrast Enhancements)
* **Medical Image Processing:** NiBabel (3D NIfTI `.nii` / `.nii.gz` slicing & normalization)
* **Backend API:** FastAPI, Uvicorn, Jinja2Templates
* **Frontend Dashboard:** Vanilla JavaScript, HTML5, CSS3 (Modern Material Dashboard)

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Pan_Organ_AI_Dashboard.git
cd Pan_Organ_AI_Dashboard
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the Dashboard Server
```bash
cd backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### 4. Open in Browser
Visit **`http://127.0.0.1:8000`** in your browser, drag and drop any test scan from `Sample Test images/`, and click **Analyze Scan**!

---

## 📂 Project Structure

```
Pan_Organ_AI_Dashboard/
├── backend/
│   ├── main.py                  # FastAPI server & route handlers
│   ├── inference.py             # YOLOv8 + Attention U-Net AI pipeline
│   ├── clinical_advisory.py     # Simplified clinical & medication knowledge base
│   ├── templates/
│   │   └── index.html           # Clinical Dashboard UI
│   └── static/
│       ├── style.css            # Material design styles & print formatting
│       └── script.js            # Frontend interactivity & real-time opacity slider
├── Sample Test images/          # Curated test slices across all 6 organs
├── yolo_best.pt                 # Trained YOLOv8 Multi-Organ Detector weights (6.2 MB)
├── unet_best.pth                # Trained Attention U-Net Segmenter weights (2.0 MB)
├── requirements.txt             # Project Python dependencies
└── README.md                    # Project Documentation
```

---

## ⚖️ Clinical Disclaimer
*This system is developed for experimental, decision-support, and educational purposes as part of an IBM internship project. All diagnostic impressions and therapeutic recommendations should be verified by a certified healthcare professional.*

---
*Built with ❤️ for IBM Internship Project*
