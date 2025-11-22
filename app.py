import os, io, base64, datetime
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from pymongo import MongoClient
from PIL import Image
import numpy as np
from iris_utils import get_iris_embedding_from_pil, L2_normalize

load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
PORT = int(os.getenv("PORT", 5000))
THRESHOLD = float(os.getenv("THRESHOLD", 0.72))

client = MongoClient(MONGO_URI)
db = client.get_default_database()
users_col = db["users"]
attempts_col = db["attempts"]

app = Flask(__name__, static_folder="static", template_folder="templates")

def decode_base64_image(data_url):
    header, encoded = data_url.split(",", 1)
    data = base64.b64decode(encoded)
    return Image.open(io.BytesIO(data)).convert("RGB")

def cosine_similarity(a,b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    return float(np.dot(a,b) / ((np.linalg.norm(a)*np.linalg.norm(b))+1e-10))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET"])
def register_page():
    return render_template("register.html")

@app.route("/payment", methods=["GET"])
def payment_page():
    return render_template("payment.html")

@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json()
    name, email, mobile, card_no = data.get("name",""), data.get("email",""), data.get("mobile",""), data.get("card_no","")
    captures = data.get("captures", [])

    if len(captures) < 3:
        return jsonify({"ok": False, "error": "Need 3 captures"}), 400

    embeddings = []
    for cap in captures[:3]:
        try:
            img = decode_base64_image(cap)
            emb = get_iris_embedding_from_pil(img)
            if emb is not None:
                embeddings.append(emb)
        except:
            continue

    if len(embeddings) == 0:
        return jsonify({"ok": False, "error": "Failed to extract iris"}), 400

    avg_emb = np.mean(embeddings, axis=0).tolist()
    users_col.insert_one({
        "name": name,
        "email": email,
        "mobile": mobile,
        "card_no": card_no,
        "iris_embedding": avg_emb
    })
    return jsonify({"ok": True, "msg": "User registered"})

@app.route("/api/verify_payment", methods=["POST"])
def api_verify_payment():
    data = request.get_json()
    card_no, capture = data.get("card_no",""), data.get("capture")

    if not capture:
        return jsonify({"ok": False, "error": "No capture"}), 400

    try:
        img = decode_base64_image(capture)
        emb = get_iris_embedding_from_pil(img)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Failed: {str(e)}"}), 400

    if emb is None:
        return jsonify({"ok": False, "error": "No iris detected"}), 400

    user = users_col.find_one({"card_no": card_no})
    if not user:
        return jsonify({"ok": True, "success": False, "msg": "User not found"})

    db_emb = np.array(user["iris_embedding"])
    score = cosine_similarity(emb, db_emb)
    success = score >= THRESHOLD

    attempts_col.insert_one({
        "card_no": card_no,
        "name": user.get("name"),
        "score": score,
        "success": success,
        "time": datetime.datetime.utcnow()
    })

    if success:
        return jsonify({"ok": True, "success": True, "msg": f"Payment Successful! Thank you, {user['name']}."})
    else:
        return jsonify({"ok": True, "success": False, "msg": f"Verification Failed, {user['name']}, please try again."})

if __name__ == "__main__":
    print("Running on port", PORT)
    app.run(host="0.0.0.0", port=PORT, debug=True)
