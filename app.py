from flask import Flask, request, render_template, jsonify
import os, uuid, requests
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T

# ---------- Model definition (same as your notebook) ----------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super().__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        self.up1 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.conv1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv4 = DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, n_classes, 1)
    def forward(self, x):
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.down4(x4)
        x = self.up1(x5); x = self.conv1(torch.cat([x, x4], 1))
        x = self.up2(x);  x = self.conv2(torch.cat([x, x3], 1))
        x = self.up3(x);  x = self.conv3(torch.cat([x, x2], 1))
        x = self.up4(x);  x = self.conv4(torch.cat([x, x1], 1))
        return self.outc(x)

# ---------- App setup ----------
app = Flask(__name__)
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/results", exist_ok=True)

# ---- download model once if missing ----
MODEL_PATH = "unet_flood_model.pth"
MODEL_URL  = os.environ.get("MODEL_URL", "https://www.dropbox.com/scl/fi/o0hdhcgmcs51bih3gw6qr/unet_flood_model.pth?rlkey=lk93l1zcgz1zfjf9t6ei3d014&st=r1kr74hd&dl=1")

if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    with requests.get(MODEL_URL, timeout=600, stream=True) as r:
        r.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    print("✅ Model downloaded")



# --------- Load model ---------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.eval()


# Same preprocessing as training
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

def predict_mask(pil_img: Image.Image, thresh: float = 0.5):
    x = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        y = torch.sigmoid(model(x))
    mask = (y > thresh).float().squeeze().cpu().numpy()  # (H,W)
    return mask

def make_overlay(img_rgb: Image.Image, mask: np.ndarray, alpha=0.5):
    # resize mask back to original image size
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize(img_rgb.size, Image.NEAREST)
    # create color mask (red) and alpha blend
    color = Image.new("RGBA", img_rgb.size, (255, 0, 0, 0))
    color_np = np.array(color)
    mask_np = np.array(mask_img)
    color_np[..., 3] = (mask_np > 127).astype(np.uint8) * int(255 * alpha)
    overlay = Image.alpha_composite(img_rgb.convert("RGBA"), Image.fromarray(color_np))
    return mask_img, overlay.convert("RGB")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")          # may be empty on re-run
        threshold = float(request.form.get("threshold", 0.5))
        alpha = float(request.form.get("alpha", 0.5))
        existing_path = request.form.get("existing_path")  # hidden input

        in_path = None

        if file and file.filename:
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in [".jpg", ".jpeg", ".png"]:
                return render_template("index.html", error="Please upload a JPG or PNG.")
            uid = uuid.uuid4().hex[:10]
            in_path = f"static/uploads/{uid}{ext}"
            file.save(in_path)
        elif existing_path and os.path.exists(existing_path):
            # reuse previously uploaded image
            in_path = existing_path
        else:
            return render_template("index.html", error="Upload an image first.")

        # run prediction
        img = Image.open(in_path).convert("RGB")
        mask = predict_mask(img, thresh=threshold)
        mask_img, overlay = make_overlay(img, mask, alpha=alpha)

        uid = os.path.splitext(os.path.basename(in_path))[0]
        mask_path = f"static/results/{uid}_mask.png"
        overlay_path = f"static/results/{uid}_overlay.png"
        mask_img.save(mask_path)
        overlay.save(overlay_path)

        return render_template(
            "index.html",
            uploaded_image=in_path,                 # keep showing the same image
            result_image=mask_path,
            overlay_image=overlay_path,
            threshold=f"{threshold:.2f}",
            alpha=f"{alpha:.2f}",
        )

    # GET
    return render_template("index.html")

# Simple JSON API
@app.route("/predict", methods=["POST"])
def api_predict():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "no file"}), 400
    uid = uuid.uuid4().hex
    in_path = f"static/uploads/{uid}.png"
    file.save(in_path)
    img = Image.open(in_path).convert("RGB")
    mask = predict_mask(img)
    mask_img, overlay = make_overlay(img, mask, alpha=0.5)
    mask_path = f"static/results/{uid}_mask.png"
    mask_img.save(mask_path)
    return jsonify({"mask_path": mask_path})

if __name__ == "__main__":
    # Optional: limit CPU threads if needed
    # torch.set_num_threads(1)
    app.run(debug=True)
