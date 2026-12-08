
import os
import cv2
import logging
from pathlib import Path
from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, jsonify
)
from werkzeug.utils import secure_filename

# ----------------------------------
# FLASK APPLICATION CONFIGURATION
# ----------------------------------

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY", "smart-traffic-secret-key"
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# ----------------------------------
# GLOBAL VARIABLES
# ----------------------------------

total_vehicles = 0
total_detections = 0
latest_density = "Low"
latest_signal = "Green"

model = None
model_error = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# COCO vehicle class IDs:
# 2 = Car
# 3 = Motorcycle
# 5 = Bus
# 7 = Truck

VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


# ----------------------------------
# LOAD YOLO MODEL WHEN REQUIRED
# ----------------------------------

def get_model():
    global model, model_error

    if model is not None:
        return model

    if model_error:
        raise RuntimeError(model_error)

    try:
        from ultralytics import YOLO

        model_path = os.environ.get(
            "YOLO_MODEL_PATH", "yolov8n.pt"
        )

        logger.info("Loading YOLO model: %s", model_path)

        model = YOLO(model_path)

        logger.info("YOLO model loaded successfully")

        return model

    except Exception as e:
        model_error = str(e)
        logger.exception("Model loading failed")
        raise RuntimeError(
            "Unable to load YOLO model. Check model setup."
        )


# ----------------------------------
# HELPER FUNCTIONS
# ----------------------------------

def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def get_traffic_status(count):
    if count < 10:
        return "Low", "Green"

    elif count < 25:
        return "Medium", "Yellow"

    else:
        return "High", "Red"


# ----------------------------------
# HOME PAGE
# ----------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ----------------------------------
# DASHBOARD PAGE
# ----------------------------------

@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        total_vehicles=total_vehicles,
        total_detections=total_detections,
        density=latest_density,
        signal=latest_signal
    )


# ----------------------------------
# VEHICLE DETECTION PAGE
# ----------------------------------

@app.route("/detection")
def detection():
    return render_template(
        "detection.html",
        result=None
    )


# ----------------------------------
# ANALYTICS PAGE
# ----------------------------------

@app.route("/analytics")
def analytics():
    return render_template(
        "analytics.html",
        total_vehicles=total_vehicles,
        total_detections=total_detections,
        density=latest_density,
        signal=latest_signal
    )


# ----------------------------------
# VEHICLE DETECTION FUNCTION
# ----------------------------------

@app.route("/detect", methods=["POST"])
def detect():

    global total_vehicles
    global total_detections
    global latest_density
    global latest_signal

    if "file" not in request.files:
        flash("Please select an image.")
        return redirect(url_for("detection"))

    file = request.files["file"]

    if file.filename == "":
        flash("No image selected.")
        return redirect(url_for("detection"))

    if not allowed_file(file.filename):
        flash("Upload JPG, JPEG or PNG images only.")
        return redirect(url_for("detection"))

    filename = secure_filename(file.filename)

    if not filename:
        flash("Invalid filename.")
        return redirect(url_for("detection"))

    input_path = UPLOAD_FOLDER / filename

    try:
        file.save(str(input_path))

        # Read uploaded image
        image = cv2.imread(str(input_path))

        if image is None:
            raise ValueError("Unable to read uploaded image.")

        # Load YOLO model
        yolo = get_model()

        # Perform vehicle detection
        results = yolo.predict(
            source=image,
            conf=0.35,
            verbose=False
        )

        vehicle_counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

        vehicle_count = 0

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                if class_id in VEHICLE_CLASSES:

                    vehicle_name = VEHICLE_CLASSES[class_id]

                    vehicle_counts[vehicle_name] += 1
                    vehicle_count += 1

        # Draw detection boxes
        annotated_image = results[0].plot()

        output_filename = "detected_" + filename

        output_path = UPLOAD_FOLDER / output_filename

        success = cv2.imwrite(
            str(output_path),
            annotated_image
        )

        if not success:
            raise RuntimeError("Unable to save detection result.")

        # Update traffic statistics
        total_vehicles += vehicle_count
        total_detections += 1

        latest_density, latest_signal = (
            get_traffic_status(vehicle_count)
        )

        result_data = {
            "vehicle_count": vehicle_count,
            "vehicle_counts": vehicle_counts,
            "density": latest_density,
            "signal": latest_signal,
            "image": url_for(
                "static",
                filename="uploads/" + output_filename
            )
        }

        return render_template(
            "detection.html",
            result=result_data
        )

    except Exception as e:

        logger.exception("Vehicle detection failed")

        flash(str(e))

        return redirect(url_for("detection"))


# ----------------------------------
# TRAFFIC STATISTICS API
# ----------------------------------

@app.route("/api/stats")
def api_stats():

    return jsonify({
        "total_vehicles": total_vehicles,
        "total_detections": total_detections,
        "traffic_density": latest_density,
        "traffic_signal": latest_signal
    })


# ----------------------------------
# HEALTH CHECK ROUTE
# ----------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "running",
        "application": "Smart Traffic Management System"
    })


# ----------------------------------
# ERROR HANDLING
# ----------------------------------

@app.errorhandler(404)
def page_not_found(error):
    return "Page not found", 404


@app.errorhandler(413)
def file_too_large(error):
    return "File size exceeds 50 MB limit.", 413


@app.errorhandler(500)
def internal_error(error):
    logger.exception("Internal server error")
    return "Internal server error", 500


# ----------------------------------
# RUN APPLICATION
# ----------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
