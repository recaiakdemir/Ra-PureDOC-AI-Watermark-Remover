"""
PureDoc - AI Document Watermark Remover
========================================
A Flask web application for removing watermarks from PDF documents and images
using AI-powered inpainting technology (LaMa) and OCR-based detection.

Run:
    Terminal 1: python -m iopaint start --model lama --device cuda --port 7860
    Terminal 2: python app.py

Then open http://localhost:5000 in your browser

Features:
    - 3 Detection Modes: Manual, Auto (NotebookLM), Custom Keywords
    - AI-powered cleaning using LaMa model
    - PDF multi-page processing
    - Session-based file management
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os
import io
import base64
import cv2
import numpy as np
from PIL import Image
import torch
import requests
import fitz
from flask import Flask, render_template, request, jsonify, send_file, session
from flask_cors import CORS
from urllib.parse import urlparse

# ============================================================================
# FLASK APP CONFIGURATION
# ============================================================================

app = Flask(__name__)
app.secret_key = os.urandom(32)
CORS(app)

# ============================================================================
# ENVIRONMENT VARIABLES
# ============================================================================

# Get the IOPAINT_URL from environment variables
# Default to host.docker.internal for easy Docker-to-Host communication
raw_url = os.getenv("IOPAINT_URL", "http://host.docker.internal:7860").strip()

# Add schema if missing (e.g., if user only writes 192.168.1.50:7860)
if not raw_url.startswith(("http://", "https://")):
    raw_url = f"http://{raw_url}"

# Final URL cleaned of trailing slashes
IOPAINT_URL = raw_url.rstrip("/")

# Default keywords for NotebookLM watermark detection
DEFAULT_KEYWORDS = ["notebooklm", "notebook lm", "made with notebooklm"]

# ============================================================================
# IOPAINT SERVER CONNECTION
# ============================================================================


def check_iopaint_server():
    """
    Checks the connectivity to the IOPaint server.

    This function attempts to establish a TCP connection to the IOPaint
    server to determine if it's running and accessible.

    Returns:
        bool: True if IOPaint server is reachable, False otherwise
    """
    import socket

    parsed_url = urlparse(IOPAINT_URL)
    host = parsed_url.hostname or "host.docker.internal"
    port = parsed_url.port or 7860

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)  # 2 seconds timeout for network latency
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except Exception as e:
        print(f"[ERROR] Connection to IOPaint failed: {e}")
        return False


# ============================================================================
# WATERMARK DETECTION - OCR (EASYOCR)
# ============================================================================


def detect_watermark_easyocr(image, keywords):
    """
    Detects watermarks in an image using EasyOCR based on specified keywords.

    This function performs OCR on the input image and searches for instances
    of the specified keywords. When a match is found, it creates a bounding
    box around the detected text region.

    Args:
        image: PIL Image or numpy array, the input image to scan
        keywords: list of strings, keywords to search for in OCR results

    Returns:
        list: List of detection dictionaries, each containing:
            - bbox: [x1, y1, x2, y2] coordinates
            - text: detected text content
            - confidence: OCR confidence score
    """
    import easyocr

    # Initialize EasyOCR reader with English language support
    # GPU is used if available, otherwise falls back to CPU
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    results = reader.readtext(np.array(image))

    detections = []
    for bbox, text, confidence in results:
        text_lower = text.lower().strip()
        for keyword in keywords:
            if keyword.lower() in text_lower:
                # Convert bounding box to rectangle coordinates
                pts = np.array(bbox, dtype=np.int32)
                x, y, cw, ch = cv2.boundingRect(pts)

                # Add padding around detected region for better coverage
                pad = 15
                detections.append(
                    {
                        "bbox": [max(0, x - pad), max(0, y - pad), x + cw + pad, y + ch + pad],
                        "text": text,
                        "confidence": confidence,
                    }
                )
    return detections


# ============================================================================
# WATERMARK DETECTION - CORNER REGION
# ============================================================================


def detect_watermark_corner(image):
    """
    Detects watermarks in the bottom-right corner of the image.

    This function scans the bottom-right corner region (15% from edges)
    for any text or logo-like content that might be a watermark.
    Uses image thresholding and contour detection.

    Args:
        image: numpy array, the input image in RGB format

    Returns:
        list: List of detection dictionaries with bounding boxes
    """
    h, w = image.shape[:2]

    # Define corner region (bottom-right 15% of image)
    corner_region = image[int(h * 0.85) :, int(w * 0.85) :]

    # Convert to grayscale and threshold
    gray = cv2.cvtColor(corner_region, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

    # Find contours in the corner region
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for cnt in contours:
        # Filter out small contours (likely noise)
        if cv2.contourArea(cnt) > 50:
            x, y, cw, ch = cv2.boundingRect(cnt)
            pad = 10

            # Convert to global coordinates (relative to full image)
            global_x = int(w * 0.85) + x - pad
            global_y = int(h * 0.85) + y - pad

            detections.append(
                {
                    "bbox": [global_x, global_y, global_x + cw + pad * 2, global_y + ch + pad * 2],
                    "text": "corner_detection",
                    "confidence": 0.8,
                }
            )
    return detections


# ============================================================================
# WATERMARK DETECTION - COMBINED
# ============================================================================


def detect_watermarks(image, keywords):
    """
    Combines OCR-based and corner detection methods for comprehensive detection.

    This function runs both EasyOCR detection and corner region detection,
    then merges the results into a single list.

    Args:
        image: PIL Image or numpy array, the input image
        keywords: list of strings, keywords for OCR detection

    Returns:
        list: Combined list of detections from both methods
    """
    image_array = np.array(image)

    # Run OCR detection
    ocr_detections = detect_watermark_easyocr(image, keywords)

    # Run corner detection
    corner_detections = detect_watermark_corner(image_array)

    # Combine results
    return ocr_detections + corner_detections


# ============================================================================
# WATERMARK REMOVAL - IOPAINT (LAMA)
# ============================================================================


def remove_watermark_iopaint(image, mask):
    """
    Removes watermarks using IOPaint's LaMa inpainting model.

    This function sends the image and mask to the IOPaint server which
    uses AI to intelligently fill in the masked regions based on
    surrounding content.

    Args:
        image: numpy array, the input image in BGR format
        mask: numpy array, binary mask (255 = watermark region, 0 = keep)

    Returns:
        numpy array: The inpainted image, or None if operation failed
    """
    # Encode image and mask to PNG format
    _, img_encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    _, mask_encoded = cv2.imencode(".png", mask)

    # Convert to base64
    img_b64 = base64.b64encode(img_encoded.tobytes()).decode()
    mask_b64 = base64.b64encode(mask_encoded.tobytes()).decode()

    # Prepare API payload
    payload = {
        "image": img_b64,
        "mask": mask_b64,
        "prompt": "",
        "negative_prompt": "",
        "seed": 42,
        "guidance_scale": 1.0,
        "num_inference_steps": 25,
        "model": "lama",
    }

    try:
        # Send request to IOPaint API
        response = requests.post(f"{IOPAINT_URL}/api/v1/inpaint", json=payload, timeout=120)

        # Check for successful image response
        if response.status_code == 200 and response.headers.get("content-type", "").startswith(
            "image"
        ):
            result_image = Image.open(io.BytesIO(response.content)).convert("RGB")
            return np.array(result_image)
    except Exception as e:
        print(f"IOPaint error: {e}")

    return None


# ============================================================================
# WATERMARK REMOVAL - OPENCV (FALLBACK)
# ============================================================================


def remove_watermark_opencv(image, mask):
    """
    Removes watermarks using OpenCV inpainting (Telea algorithm).

    This is a fallback method when IOPaint is unavailable. It uses
    a simple neighbor-averaging algorithm to fill masked regions.

    Args:
        image: numpy array, the input image in RGB format
        mask: numpy array, binary mask (255 = watermark region, 0 = keep)

    Returns:
        numpy array: The cleaned image
    """
    result = image.copy()

    # Process each pixel in the watermark region
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            if mask[y, x] > 127:  # Watermark pixel
                neighbors = []

                # Check 7x7 neighborhood
                for dy in [-3, -2, -1, 0, 1, 2, 3]:
                    for dx in [-3, -2, -1, 0, 1, 2, 3]:
                        ny, nx = y + dy, x + dx

                        # Check bounds and if neighbor is not in watermark region
                        if (
                            0 <= ny < image.shape[0]
                            and 0 <= nx < image.shape[1]
                            and mask[ny, nx] < 127
                        ):
                            neighbors.append(image[ny, nx])

                # Replace with average of neighbors
                if neighbors:
                    result[y, x] = np.mean(neighbors, axis=0).astype(np.uint8)

    return result


# ============================================================================
# MAIN IMAGE PROCESSING FUNCTION
# ============================================================================


def process_image(image, model_type, keywords, detections=None):
    """
    Main function to process an image and remove detected watermarks.

    This function orchestrates the watermark removal process:
    1. Detects watermarks if not provided
    2. Creates a mask from detections
    3. Attempts AI-based removal (LaMa) if available
    4. Falls back to OpenCV method if AI fails

    Args:
        image: PIL Image, the input image to process
        model_type: str, either "lama" (AI) or "opencv" (fallback)
        keywords: list of strings, keywords for detection
        detections: list, optional pre-detected watermark regions

    Returns:
        tuple: (processed_image, status_message, mask_array)
    """
    image_array = np.array(image)

    # Detect watermarks if not provided
    if detections is None:
        detections = detect_watermarks(image, keywords)

    # Return original if nothing detected
    if not detections:
        return image, "No watermark detected", None

    # Create binary mask from detections
    mask = np.zeros(image_array.shape[:2], dtype=np.uint8)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        mask[y1:y2, x1:x2] = 255

    # Try LaMa AI model first if selected and available
    if model_type == "lama" and check_iopaint_server():
        result = remove_watermark_iopaint(image_array, mask)
        if result is not None:
            return Image.fromarray(result), f"Removed {len(detections)} regions (LaMa)", mask

    # Fallback to OpenCV method
    result = remove_watermark_opencv(image_array, mask)
    return Image.fromarray(result), f"Removed {len(detections)} regions (OpenCV)", mask


# ============================================================================
# FLASK ROUTES
# ============================================================================


@app.route("/")
def index():
    """
    Main route - serves the frontend application.

    Initializes session storage for cleaned files if not present.

    Returns:
        HTML: The main application page (index.html)
    """
    if "cleaned_files" not in session:
        session["cleaned_files"] = []
    return render_template("index.html")


# -------------------------------------------------------------------------
# Session Management - Get Cleaned Files
# -------------------------------------------------------------------------


@app.route("/cleaned-files", methods=["GET"])
def get_cleaned_files():
    """
    Retrieves the list of cleaned files from the current session.

    Returns:
        JSON: Dictionary containing list of cleaned file metadata
    """
    if "cleaned_files" not in session:
        session["cleaned_files"] = []
    return jsonify({"cleaned_files": session.get("cleaned_files", [])})


# -------------------------------------------------------------------------
# Session Management - Add Cleaned File
# -------------------------------------------------------------------------


@app.route("/cleaned-files", methods=["POST"])
def add_cleaned_file():
    """
    Adds a cleaned file record to the current session.

    Expects JSON with: filename, original_filename, is_pdf, timestamp, preview_pages

    Returns:
        JSON: Status and total count of cleaned files
    """
    data = request.json
    filename = data.get("filename")
    original_filename = data.get("original_filename")
    is_pdf = data.get("is_pdf", False)
    timestamp = data.get("timestamp")

    if "cleaned_files" not in session:
        session["cleaned_files"] = []

    cleaned_files = session["cleaned_files"]
    cleaned_files.append(
        {
            "filename": filename,
            "original_filename": original_filename,
            "is_pdf": is_pdf,
            "timestamp": timestamp,
            "preview_pages": data.get("preview_pages", []),
        }
    )
    session["cleaned_files"] = cleaned_files

    return jsonify({"status": "added", "total": len(cleaned_files)})


# -------------------------------------------------------------------------
# Session Management - Delete Cleaned File
# -------------------------------------------------------------------------


@app.route("/cleaned-files/<filename>", methods=["DELETE"])
def delete_cleaned_file(filename):
    """
    Removes a specific cleaned file from the session.

    Args:
        filename: str, the filename to remove

    Returns:
        JSON: Status and remaining count
    """
    if "cleaned_files" not in session:
        session["cleaned_files"] = []

    cleaned_files = session["cleaned_files"]
    cleaned_files = [f for f in cleaned_files if f.get("filename") != filename]
    session["cleaned_files"] = cleaned_files

    return jsonify({"status": "deleted", "filename": filename, "remaining": len(cleaned_files)})


# -------------------------------------------------------------------------
# Session Management - Clear All Files
# -------------------------------------------------------------------------


@app.route("/cleaned-files/clear", methods=["POST"])
def clear_cleaned_files():
    """
    Clears all cleaned files from the current session.

    Returns:
        JSON: Confirmation status
    """
    session["cleaned_files"] = []
    return jsonify({"status": "cleared"})


# -------------------------------------------------------------------------
# File Upload Endpoint
# -------------------------------------------------------------------------


@app.route("/upload", methods=["POST"])
def upload():
    """
    Handles file uploads (PDF or images).

    For PDFs: Converts all pages to individual PNG images
    For images: Returns the single image file

    Returns:
        JSON: List of image filenames, is_pdf flag, page count, original filename
    """
    # Validate file presence
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Save to temporary upload directory
    filepath = os.path.join("static", "uploads", file.filename)
    os.makedirs("static/uploads", exist_ok=True)
    file.save(filepath)

    # Check if uploaded file is PDF
    is_pdf = file.filename.lower().endswith(".pdf")

    if is_pdf:
        # Convert all PDF pages to images
        pdf_doc = fitz.open(filepath)
        num_pages = len(pdf_doc)
        page_files = []

        for page_num in range(num_pages):
            page = pdf_doc[page_num]
            # Render page at 2x resolution for better quality
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img_path = filepath.replace(".pdf", f"_page{page_num}.png")
            img.save(img_path)
            page_files.append(os.path.basename(img_path))

        pdf_doc.close()

        return jsonify(
            {
                "images": page_files,
                "is_pdf": True,
                "num_pages": num_pages,
                "filename": file.filename,
            }
        )
    else:
        # Single image file
        return jsonify(
            {"images": [file.filename], "is_pdf": False, "num_pages": 1, "filename": file.filename}
        )


# -------------------------------------------------------------------------
# Server Status Endpoint
# -------------------------------------------------------------------------


@app.route("/status", methods=["GET"])
def get_status():
    """
    Checks the status of the IOPaint server connection.

    Used by frontend to determine which processing mode is available.

    Returns:
        JSON: IOPaint running status, server URL, and model name
    """
    iopaint_running = check_iopaint_server()
    return jsonify(
        {"iopaint_running": iopaint_running, "iopaint_url": IOPAINT_URL, "model": "lama"}
    )


# -------------------------------------------------------------------------
# Watermark Detection Endpoint
# -------------------------------------------------------------------------


@app.route("/detect", methods=["POST"])
def detect():
    """
    Detects watermarks in an uploaded image using OCR and corner detection.

    Expects JSON with:
        - image: filename of the image to scan
        - keywords: optional custom keywords for detection

    Returns:
        JSON: List of detections with bounding boxes, image dimensions
    """
    try:
        data = request.json
        image_path = os.path.join("static", "uploads", data["image"])
        keywords = data.get("keywords", DEFAULT_KEYWORDS)

        img = Image.open(image_path).convert("RGB")
        detections = detect_watermarks(img, keywords)

        return jsonify(
            {"detections": detections, "image_width": img.width, "image_height": img.height}
        )
    except Exception as e:
        import traceback

        print("ERROR in /detect:", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# -------------------------------------------------------------------------
# Main Processing Endpoint
# -------------------------------------------------------------------------


@app.route("/process", methods=["POST"])
def process():
    """
    Processes uploaded files to remove watermarks.

    Supports three processing modes:
    - Manual (none): User draws rectangles on watermark areas
    - Auto (notebooklm): Automatic NotebookLM watermark detection
    - Custom (keyword): User-specified keywords for detection

    Expects JSON with:
        - images: list of page image filenames
        - is_pdf: boolean indicating if source is PDF
        - filename: original filename
        - model: "lama" or "opencv"
        - auto_detect: detection mode
        - keywords: custom keywords (for keyword mode)
        - selections: manual selections (for manual mode)

    Returns:
        JSON: Result filename, status message, preview pages (for PDFs)
    """
    data = request.json
    model_type = data.get("model", "lama")
    keywords_input = data.get("keywords", "")
    auto_detect_type = data.get("auto_detect", "none")

    # Extract request data
    images = data.get("images", [])  # List of page image filenames
    is_pdf = data.get("is_pdf", False)
    original_filename = data.get("filename", "image.png")
    selections = data.get("selections", {})  # {pageIndex: [{x1, y1, x2, y2}, ...]}

    # Convert string keys to integer keys (JSON limitation)
    selections = {int(k): v for k, v in selections.items()}

    # Parse keywords based on mode
    if auto_detect_type == "keyword" and keywords_input.strip():
        keywords = [k.strip() for k in keywords_input.split(",") if k.strip()]
    else:
        keywords = DEFAULT_KEYWORDS

    print(f"Processing: mode={auto_detect_type}, images={len(images)}, selections={selections}")

    # ========================================
    # PDF PROCESSING (Multi-page)
    # ========================================
    if is_pdf:
        result_filename = f"cleaned_{original_filename}"
        result_path = os.path.join("static", "uploads", result_filename)

        # Open original PDF
        pdf_path = os.path.join("static", "uploads", original_filename)
        pdf_doc = fitz.open(pdf_path)
        output_pdf = fitz.open()

        num_pages = len(pdf_doc)
        cleaned_pages = []

        # Collect manual selections from all pages
        manual_selections = []
        if selections and auto_detect_type == "none":
            for page_idx, page_sels in selections.items():
                if page_sels and isinstance(page_sels, list):
                    for sel in page_sels:
                        if sel and sel.get("x1") is not None and sel.get("x2") is not None:
                            manual_selections.append(
                                {
                                    "bbox": [
                                        int(sel["x1"]),
                                        int(sel["y1"]),
                                        int(sel["x2"]),
                                        int(sel["y2"]),
                                    ],
                                    "text": "manual",
                                    "confidence": 1.0,
                                }
                            )

            print(f"Manual selections: {len(manual_selections)} total regions across pages")

        # Process each page
        for page_num in range(num_pages):
            page = pdf_doc[page_num]
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            # Determine detections for this page
            detections = None

            # 1. Use manual selection
            if auto_detect_type == "none" and manual_selections:
                detections = manual_selections

            # 2. Auto detection modes
            elif not detections and auto_detect_type != "none":
                if auto_detect_type == "notebooklm":
                    detections = detect_watermarks(page_img, DEFAULT_KEYWORDS)
                elif auto_detect_type == "keyword":
                    if keywords:
                        detections = detect_watermarks(page_img, keywords)
                    if not detections:
                        detections = detect_watermarks(page_img, DEFAULT_KEYWORDS)

            # Process the page
            if detections:
                processed_img, _, _ = process_image(page_img, model_type, keywords, detections)
            else:
                processed_img = page_img  # No detection, keep original

            # Save cleaned page for preview
            cleaned_page_path = os.path.join(
                "static",
                "uploads",
                f"{original_filename.replace('.pdf', '')}_page{page_num}_cleaned.png",
            )
            processed_img.save(cleaned_page_path)
            cleaned_pages.append(os.path.basename(cleaned_page_path))

            # Add to output PDF
            page_bytes = io.BytesIO()
            processed_img.save(page_bytes, format="PNG")
            page_pixmap = fitz.Pixmap(page_bytes.getvalue())
            new_page = output_pdf.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, pixmap=page_pixmap)

        # Save final PDF
        output_pdf.save(result_path)
        output_pdf.close()
        pdf_doc.close()
        status = f"Processed {num_pages} pages"

        # Add to session
        if "cleaned_files" not in session:
            session["cleaned_files"] = []

        session["cleaned_files"].append(
            {
                "filename": result_filename,
                "original_filename": original_filename,
                "is_pdf": is_pdf,
                "timestamp": str(int(__import__("time").time())),
                "preview_pages": cleaned_pages,
            }
        )
        session.modified = True

        return jsonify(
            {
                "result_image": result_filename,
                "status": status,
                "cleaned_pages": cleaned_pages,
            }
        )

    # ========================================
    # SINGLE IMAGE PROCESSING
    # ========================================
    else:
        # Single image processing
        image_path = os.path.join("static", "uploads", images[0] if images else original_filename)
        img = Image.open(image_path).convert("RGB")

        detections = None

        # Handle manual selections
        if selections and auto_detect_type == "none":
            page_sels = selections.get(0, [])
            if page_sels and isinstance(page_sels, list):
                detections = []
                for sel in page_sels:
                    if sel and sel.get("x1") is not None and sel.get("x2") is not None:
                        detections.append(
                            {
                                "bbox": [
                                    int(sel["x1"]),
                                    int(sel["y1"]),
                                    int(sel["x2"]),
                                    int(sel["y2"]),
                                ],
                                "text": "manual",
                                "confidence": 1.0,
                            }
                        )
        # Auto detection modes
        elif auto_detect_type != "none":
            if auto_detect_type == "notebooklm":
                detections = detect_watermarks(img, DEFAULT_KEYWORDS)
            elif auto_detect_type == "keyword":
                if keywords:
                    detections = detect_watermarks(img, keywords)
                if not detections:
                    detections = detect_watermarks(img, DEFAULT_KEYWORDS)

        # Process the image
        result_img, status, mask = process_image(img, model_type, keywords, detections)

        # Save result
        result_filename = f"cleaned_{original_filename}"
        result_path = os.path.join("static", "uploads", result_filename)
        result_img.save(result_path)

        # Add to session
        if "cleaned_files" not in session:
            session["cleaned_files"] = []

        session["cleaned_files"].append(
            {
                "filename": result_filename,
                "original_filename": original_filename,
                "is_pdf": is_pdf,
                "timestamp": str(int(__import__("time").time())),
                "preview_pages": [],
            }
        )
        session.modified = True

        return jsonify(
            {
                "result_image": result_filename,
                "status": status,
            }
        )


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
