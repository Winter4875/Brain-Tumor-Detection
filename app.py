
from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory
from PIL import Image
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import onnxruntime as ort
import numpy as np
import os
import sqlite3
import uuid

app = Flask(__name__)

# Secret key
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "local-development-key-change-before-deployment"
)

app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Load ONNX model
MODEL_PATH = "models/brain_tumor_model.onnx"

session_model = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session_model.get_inputs()[0].name

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]


# Database connection
def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn


# Initialize database
def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            prediction TEXT,
            confidence REAL
        )
    """)

    columns = [
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(predictions)"
        ).fetchall()
    ]

    if "user_id" not in columns:
        conn.execute(
            "ALTER TABLE predictions ADD COLUMN user_id INTEGER"
        )

    conn.commit()
    conn.close()


# Login protection
def login_required(route):
    @wraps(route)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        return route(*args, **kwargs)

    return wrapper


# Image prediction
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = session_model.run(
        None,
        {input_name: image_array}
    )[0]

    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index]) * 100

    return class_names[predicted_index], confidence


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Registration
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or len(password) < 8:
            return render_template(
                "register.html",
                error="Enter valid details and a password of at least 8 characters."
            )

        conn = get_db()

        try:
            hashed_password = generate_password_hash(password)

            conn.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (name, email, hashed_password)
            )

            conn.commit()

        except sqlite3.IntegrityError:
            conn.close()

            return render_template(
                "register.html",
                error="This email is already registered."
            )

        conn.close()

        return redirect(url_for("login"))

    return render_template("register.html")


# Login
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["name"] = user["name"]

            return redirect(url_for("home"))

        return render_template(
            "login.html",
            error="Invalid email or password."
        )

    return render_template("login.html")


# Logout
@app.route("/logout")
@login_required
def logout():

    session.clear()

    return redirect(url_for("login"))


# MRI prediction
@app.route("/predict", methods=["POST"])
@login_required
def predict():

    if "mri_image" not in request.files:
        return "No image selected.", 400

    file = request.files["mri_image"]

    if file.filename == "":
        return "No image selected.", 400

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in [".jpg", ".jpeg", ".png"]:
        return "Only JPG and PNG images are allowed.", 400

    filename = str(uuid.uuid4()) + extension
    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    try:
        image = Image.open(file.stream)
        image.verify()

        file.stream.seek(0)
        file.save(filepath)

        prediction, confidence = predict_image(filepath)

    except Exception:
        if os.path.exists(filepath):
            os.remove(filepath)

        return "Image processing or prediction failed.", 400

    conn = get_db()

    conn.execute(
        """
        INSERT INTO predictions
        (filename, prediction, confidence, user_id)
        VALUES (?, ?, ?, ?)
        """,
        (
            filename,
            prediction,
            confidence,
            session["user_id"]
        )
    )

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        filename=filename,
        prediction=prediction,
        confidence=confidence
    )


# Dashboard
@app.route("/dashboard")
@login_required
def dashboard():

    conn = get_db()
    user_id = session["user_id"]

    total = conn.execute(
        """
        SELECT COUNT(*)
        FROM predictions
        WHERE user_id = ?
        """,
        (user_id,)
    ).fetchone()[0]

    counts = conn.execute(
        """
        SELECT prediction, COUNT(*) AS total
        FROM predictions
        WHERE user_id = ?
        GROUP BY prediction
        """,
        (user_id,)
    ).fetchall()

    recent = conn.execute(
        """
        SELECT *
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 5
        """,
        (user_id,)
    ).fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total=total,
        counts=counts,
        recent=recent
    )


# Prediction history
@app.route("/history")
@login_required
def history():

    conn = get_db()

    records = conn.execute(
        """
        SELECT *
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        """,
        (session["user_id"],)
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )


# Display uploaded MRI image
@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


if __name__ == "__main__":

    init_db()

    app.run(debug=True)
