# Image Forensics: Document Deskew and Crop System

## Overview

This project provides a robust and highly efficient Python system for automatically correcting the orientation and cropping the boundaries of document images. The solution is designed to handle a wide variety of real-world scenarios, including arbitrary rotation angles, diverse backgrounds, and different document types (e.g., ID cards, passports).

The core of the system is a hybrid, multi-stage pipeline that intelligently combines several image processing techniques to achieve high accuracy while trying to meet the stringent performance target of **around 100ms per image**.

---

## Key Features

* **Hybrid Detection Strategy**: Combines edge-based detection, color analysis, and GrabCut segmentation. This ensures high success rates across clean and cluttered backgrounds.
* **Advanced Skew Correction**: Utilizes a combination of Hough Transform and Projection Profile analysis to accurately detect and correct even minor skew angles.
* **Performance-Tuned**: Heavily optimized for speed through techniques like analysis on downscaled thumbnails, caching, parallel batch processing, and configurable performance presets (`original`, `balanced`, `fast`, `ultra-fast`).
* **Robust Heuristics**: Employs an intelligent scoring system to identify the best document candidate based on rectangularity, area, whiteness, and even aspect-ratio bonuses for common document types like passports.
* **Complete API**: Includes a bonus FastAPI application that exposes the core functionality through multiple simple and modern REST API endpoints:
  * JSON metadata + base64 (`/process`)
  * Multi-file batch processing (`/process-multi`)
  * Raw JPEG image response (renders inline in Swagger UI) (`/process-image`)
  * JSON + inline data URL preview (`/process-with-preview`)

---

## Algorithmic Approach

The processing pipeline is a carefully orchestrated sequence of steps, designed to progressively refine the image.

### Phase 1: Small-Angle Skew Correction

The first step is to correct small rotational skews (typically -15° to +15°). Operating on the full-resolution image is computationally expensive.

1.  **Thumbnail Creation**: The image is first resized to a small thumbnail (e.g., 480px on the longest side) for rapid analysis.
2.  **Hybrid Skew Estimation**: Two methods are used on the grayscale thumbnail to find the skew angle:
    * **Hough Line Transform**: Detects dominant straight lines (like text lines or table borders) and calculates their median angle.
    * **Projection Profile**: Rotates the image at small increments and calculates the variance of the horizontal projection profile. The angle with the highest variance typically corresponds to the most aligned text.
3.  **Rotation**: The original high-resolution image is then rotated by the estimated skew angle to bring it to a roughly upright position.

### Phase 2: Hybrid Boundary Detection

This is the core logic for finding the document's four corners. A hybrid approach provides a fallback mechanism, increasing robustness.

#### A. Primary Method: Edge-Based Detection

This method is fast and effective for documents with clear edges.

1.  **Color Quantization**: The thumbnail's colors are simplified using **k-means clustering** (k=6). This merges similar background colors (e.g., different shades of a wood table) into a single color, making the document stand out.
2.  **Multi-Source Masking**: Several masks are generated and combined to create a definitive document outline:
    * **Canny Edge Mask**: Finds sharp intensity changes.
    * **HSV Color Mask**: Isolates regions of low saturation and high value, characteristic of white/light-colored paper.
    * **Uniform Region Mask**: Calculates local standard deviation to find textureless areas, which is highly effective for documents like passports.
3.  **Contour Analysis & Scoring**: Contours are extracted from the combined mask. Each contour is evaluated using a scoring function that considers:
    * **Rectangularity**: How close the contour's area is to its minimum bounding rectangle's area.
    * **Area Ratio**: The contour's size relative to the total image area.
    * **Whiteness**: The average color properties inside the contour.
    * **Aspect Ratio**: A small bonus is given for aspect ratios common to passports or ID cards.
4.  **Early Exit**: If a contour scores above a high confidence threshold (e.g., 0.85), it is selected immediately, saving computation time. Otherwise, the contour with the best score is chosen.

#### B. Fallback Method: GrabCut Segmentation

If the edge-based method fails or produces a crop that is suspiciously large (e.g., >80% of the original image), the GrabCut algorithm is triggered.

1.  **Foreground Seeding**: An initial mask is created by identifying probable document pixels (based on HSV color) as the "foreground."
2.  **Iterative Segmentation**: GrabCut then iteratively refines this mask to separate the primary document object from the background.
3.  **Contour Extraction**: The largest contour from the GrabCut mask is identified, and its bounding rectangle is used.

### Phase 3: Perspective Warp & Refinement

Once the best bounding rectangle is found on the thumbnail:

1.  **Coordinate Scaling**: The corner coordinates of the rectangle are scaled back up to the original image's resolution.
2.  **Perspective Transform**: A perspective warp is applied to the original image using these four points, resulting in a perfectly rectangular, front-facing view of the document.
3.  **Tightening**: A final, quick check is performed on the warped image to trim any lingering small borders that may have been included.

### Phase 4: Padding

The final cropped image has a configurable amount of uniform white padding added to its borders, as per the requirements.

---

## Performance Optimizations

Meeting the sub-100ms target required several optimizations:

* **Analysis on Thumbnails**: Almost all detection logic (skew, boundaries) runs on small, cached thumbnails, drastically reducing computation.
* **Caching**: `lru_cache` is used for frequently created objects like morphological kernels. A custom cache stores resized images to avoid redundant work.
* **Parallel Processing**: The batch processing script uses Python's `ProcessPoolExecutor` to process multiple images in parallel, maximizing CPU utilization.
* **Code-Level Tuning**: Parameters like kernel sizes, algorithm iterations (`grabCut`), and line detection thresholds have been carefully tuned for speed without significant accuracy loss.
* **OpenCV Optimizations**: The code explicitly enables OpenCV's optimized code paths (`cv2.setUseOptimized(True)`).

---

## Project Structure

```
document_processor_project/
├── core/
│   └── document_processor.py   # Core logic provided in the assessment
├── api.py                      # FastAPI application (Bonus Challenge)
├── input_images/               # Directory for input images
├── output_images/              # Directory for processed images
├── pyproject.toml              # Poetry dependency file
└── README.md                   # This file
```

---

## Setup and Installation

This project uses [Poetry](https://python-poetry.org/) for dependency management.

1.  **Install Poetry**:
    ```bash
    pip install poetry
    ```

2.  **Clone the repository and navigate to the project directory.**

3.  **Install Dependencies**:
    ```bash
    poetry install
    ```
    This will create a virtual environment and install all necessary packages from the `pyproject.toml` file.

---

## How to Run

### 1. Command-Line Interface (for batch processing)

Place your images in the `input_images` directory. The CLI script can be run directly through Poetry.

**Basic Usage (Balanced Speed):**
```bash
poetry run python core/document_processor.py -i input_images -o output_images --parallel
```

**Fastest Speed Preset:**
```bash
poetry run python core/document_processor.py -i input_images -o output_images --speed ultra-fast --parallel
```

### 2. FastAPI Server (Bonus Challenge)


Run with:

```bash
poetry run uvicorn api:app --reload --port 8000
```

Docs: [http://localhost:8000/docs],(http://127.0.0.1:8000/docs)

---

## API Usage

### 1. `/process`

**POST** → returns JSON metadata + base64 image

**Form-data parameters:**

* `file`: uploaded image
* `padding`: (int, default 10)
* `preset`: (`balanced`, `fast`, `quality`, …)
* `profiling`: (bool)
* `jpeg_quality`: (int)
* `downscale_max_side`: (optional) resize result before encoding

**Example `curl`:**

```bash
curl -X POST "http://localhost:8000/process" \
-F "file=@/path/to/document.jpg" \
-F "padding=15" \
-F "preset=fast" \
-F "jpeg_quality=90"
```

**Response Example:**

```json
{
  "rotation_angle": 1.23,
  "skew_angle": 0.75,
  "canonical_rotation": 0,
  "processing_time_ms": 82.4,
  "original_shape": [1080, 1920, 3],
  "final_shape": [800, 1120, 3],
  "image_base64": "/9j/4AAQSkZJRgABAQ...",
  "timings": {"skew": 15, "detect": 40}
}
```

---

### 2. `/process-multi`

**POST** → batch process multiple files, returns array of results (same schema as `/process` but wrapped in `{"results": [...]}`).

**Example `curl`:**

```bash
curl -X POST "http://localhost:8000/process-multi" \
-F "files=@doc1.jpg" \
-F "files=@doc2.png" \
-F "preset=balanced" \
-F "padding=10"
```

---

### 3. `/process-image`

**POST** → returns `image/jpeg` directly (shows inline in Swagger UI).

**Example `curl`:**

```bash
curl -X POST "http://localhost:8000/process-image" \
-F "file=@/path/to/document.jpg" \
-F "preset=quality" \
--output result.jpg
```

➡️ The processed document will be saved locally as `result.jpg`.

---

### 4. `/process-with-preview`

**POST** → JSON metadata + `image_data_url` field (easy preview in browser/HTML).

**Example `curl`:**

```bash
curl -X POST "http://localhost:8000/process-with-preview" \
-F "file=@/path/to/document.jpg" \
-F "padding=20" \
-F "preset=fast"
```

**Response Example:**

```json
{
  "rotation_angle": 2.1,
  "skew_angle": 0.5,
  "canonical_rotation": 0,
  "processing_time_ms": 90.2,
  "original_shape": [1080, 1920, 3],
  "final_shape": [800, 1120, 3],
  "image_base64": "/9j/4AAQSkZJRgABAQ...",
  "image_data_url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ...",
  "timings": {"skew": 12, "detect": 45}
}
```
