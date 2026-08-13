import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import numpy as np
from scipy import ndimage

# ============================================
# 1. Model architecture (must exactly match training)
# ============================================
class CharCNN(nn.Module):
    def __init__(self, num_classes):
        super(CharCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


# ============================================
# 2. EMNIST-balanced class mapping (index -> character)
#    This is the official 47-class mapping, hardcoded here so the
#    app doesn't depend on the dataset being downloaded at runtime.
# ============================================
EMNIST_BALANCED_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")[:47]


# ============================================
# 3. Load model once, cache it (avoids reloading on every interaction)
# ============================================
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharCNN(num_classes=len(EMNIST_BALANCED_CLASSES)).to(device)
    model.load_state_dict(torch.load("char_cnn_emnist.pth", map_location=device))
    model.eval()
    return model, device


def otsu_threshold(arr):
    hist, _ = np.histogram(arr, bins=256, range=(0, 255))
    total = arr.size
    sum_all = np.dot(np.arange(256), hist)
    sum_bg, w_bg, max_var, threshold = 0, 0, 0, 0
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_all - sum_bg) / w_fg
        var_between = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    return threshold


def preprocess_image(pil_img, center_crop_frac=0.9):
    img = pil_img.convert("L")

    w, h = img.size
    cw, ch = int(w * center_crop_frac), int(h * center_crop_frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    img = img.crop((left, top, left + cw, top + ch))

    img = ImageOps.autocontrast(img)
    img = ImageOps.invert(img)
    arr = np.array(img)

    th = otsu_threshold(arr)
    bin_arr = (arr > th).astype(np.uint8)

    labeled, n = ndimage.label(bin_arr)
    if n > 0:
        sizes = ndimage.sum(bin_arr, labeled, range(1, n + 1))
        largest = np.argmax(sizes) + 1
        bin_arr = (labeled == largest).astype(np.uint8)
    bin_arr = bin_arr * 255

    coords = np.column_stack(np.where(bin_arr > 0))
    if coords.size == 0:
        return None, None
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    cropped = bin_arr[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    cropped_img = Image.fromarray(cropped)

    w2, h2 = cropped_img.size
    size = max(w2, h2)
    padded = Image.new("L", (size, size), 0)
    padded.paste(cropped_img, ((size - w2) // 2, (size - h2) // 2))
    margin = int(size * 0.25)
    final = Image.new("L", (size + 2 * margin, size + 2 * margin), 0)
    final.paste(padded, (margin, margin))
    final = final.resize((28, 28))

    tensor = transforms.ToTensor()(final)
    tensor = transforms.Normalize((0.5,), (0.5,))(tensor)
    tensor = tensor.unsqueeze(0)

    return tensor, final


# ============================================
# 4. Streamlit UI
# ============================================
st.set_page_config(page_title="Handwritten Character Recognizer", page_icon="✍️")
st.title("✍️ Handwritten Character Recognition")
st.write("Upload a photo of a single handwritten character (digit or letter).")

model, device = load_model()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file)

    col1, col2 = st.columns(2)
    with col1:
        st.image(pil_img, caption="Original upload", use_container_width=True)

    tensor, preview_img = preprocess_image(pil_img)

    if tensor is None:
        st.error("Couldn't detect a character in this image. Try a clearer, closer photo.")
    else:
        with col2:
            st.image(preview_img.resize((140, 140)), caption="What the model sees (28x28)")

        tensor = tensor.to(device)
        with torch.no_grad():
            output = model(tensor)
            probs = F.softmax(output, dim=1)
            confidence, pred_idx = torch.max(probs, 1)

        predicted_char = EMNIST_BALANCED_CLASSES[pred_idx.item()]
        confidence_pct = confidence.item() * 100

        st.markdown(f"## Prediction: **{predicted_char}**")
        st.write(f"Confidence: {confidence_pct:.1f}%")

        top5 = torch.topk(probs, 5)
        st.write("Top 5 guesses:")
        for score, idx in zip(top5.values[0], top5.indices[0]):
            st.write(f"- {EMNIST_BALANCED_CLASSES[idx.item()]}: {score.item()*100:.1f}%")
