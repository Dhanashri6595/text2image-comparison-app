import os
import uuid
from datetime import datetime
from flask import Flask, render_template, request, send_from_directory, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from diffusers import StableDiffusionPipeline
import numpy as np
import torch
import base64
from dotenv import load_dotenv
from google.cloud import aiplatform, aiplatform_v1beta1

load_dotenv()

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///images.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
migrate = Migrate(app, db)

os.makedirs("static/generated_images", exist_ok=True)
os.makedirs("static/user_colored", exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base").to(device)

aiplatform.init(project="imagen-project-459614", location="us-central1")

def call_imagen(prompt):
    try:
        print("✅ Calling Vertex AI Imagen...")
        client = aiplatform_v1beta1.PredictionServiceClient()
        endpoint = "projects/imagen-project-459614/locations/us-central1/publishers/google/models/imagegeneration@005"
        instances = [{"prompt": prompt}]
        parameters = {"sampleCount": 1}
        response = client.predict(
            endpoint=endpoint,
            instances=instances,
            parameters=parameters,
            timeout=300
        )
        print("📥 Imagen API response received.")
        if response.predictions:
            image_bytes = base64.b64decode(response.predictions[0]["bytesBase64Encoded"])
            filename = f"{uuid.uuid4().hex}_imagen.png"
            path = os.path.join("static/generated_images", filename)
            with open(path, "wb") as f:
                f.write(image_bytes)
            return filename
        else:
            print("⚠️ No predictions returned.")
    except Exception as e:
        print("❌ Vertex AI Imagen error:", e)
    return None

class ImageData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    prompt = db.Column(db.String(255))
    category = db.Column(db.String(50))
    theme = db.Column(db.String(50))
    color_filename = db.Column(db.String(255))
    sketch_filename = db.Column(db.String(255))
    imagen_filename = db.Column(db.String(255), nullable=True)
    user_colored_filename = db.Column(db.String(255), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

def generate_image(prompt, category, theme):
    if category == "kids":
        prompt += ", vibrant colors, simple shapes, cartoon style"
    elif category == "teenagers":
        prompt += ", colorful, detailed characters, fantasy style, anime-inspired"
    elif category == "adults":
        prompt += ", realistic, detailed, professional artwork"
    if theme:
        prompt += f", {theme}"

    image = pipeline(prompt, num_inference_steps=50).images[0]
    color_filename = f"{uuid.uuid4().hex}_color.png"
    color_path = os.path.join("static/generated_images", color_filename)
    image.save(color_path)

    sketch_image = apply_sketch_filter(image)
    sketch_filename = f"{uuid.uuid4().hex}_sketch.png"
    sketch_path = os.path.join("static/generated_images", sketch_filename)
    sketch_image.save(sketch_path)

    imagen_filename = call_imagen(prompt)

    return color_filename, sketch_filename, imagen_filename

def apply_sketch_filter(image):
    gray = image.convert("L")
    inverted = ImageOps.invert(gray)
    blurred = inverted.filter(ImageFilter.GaussianBlur(radius=15))

    def dodge(front, back):
        result = np.minimum(255, (front * 255) / (255 - back + 1e-6))
        return result.astype("uint8")

    sketch_array = dodge(np.array(blurred).astype('float'), np.array(gray).astype('float'))
    sketch = Image.fromarray(sketch_array)
    bw = sketch.point(lambda x: 0 if x < 160 else 255, '1')
    return bw.convert("RGB")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        prompt = request.form["prompt"]
        category = request.form["category"]
        theme = request.form.get("theme", "")
        if prompt.strip() == "":
            return render_template("index.html", error="Prompt cannot be empty!")

        color_filename, sketch_filename, imagen_filename = generate_image(prompt, category, theme)

        new_image = ImageData(
            prompt=prompt,
            category=category,
            theme=theme,
            color_filename=color_filename,
            sketch_filename=sketch_filename,
            imagen_filename=imagen_filename
        )
        db.session.add(new_image)
        db.session.commit()

        return render_template(
            "result.html",
            color_filename=color_filename,
            sketch_filename=sketch_filename,
            imagen_filename=imagen_filename
        )

    return render_template("index.html")

@app.route("/download/<filename>")
def download(filename):
    if filename in os.listdir("static/generated_images"):
        return send_from_directory("static/generated_images", filename, as_attachment=True)
    return send_from_directory("static/user_colored", filename, as_attachment=True)

@app.route("/coloring")
def coloring_page():
    filename = request.args.get("filename")
    return render_template("coloring.html", sketch_filename=filename)

@app.route("/upload_colored", methods=["POST"])
def upload_colored():
    file = request.files["colored_image"]
    original_sketch = request.form["sketch_filename"]
    image_entry = ImageData.query.filter_by(sketch_filename=original_sketch).first()
    if file and image_entry:
        filename = f"{uuid.uuid4().hex}_usercolored.png"
        path = os.path.join("static/user_colored", filename)
        file.save(path)
        image_entry.user_colored_filename = filename
        db.session.commit()
        return redirect(url_for("thank_you"))
    return "Upload failed."

@app.route("/thankyou")
def thank_you():
    return render_template("thankyou.html")

@app.route("/gallery")
def gallery():
    images = ImageData.query.order_by(ImageData.timestamp.desc()).all()
    return render_template("gallery.html", images=images)

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
