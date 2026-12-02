# BSD3513 Lab Report 5 - Computer Vision
# Simple CPU-based image classifier using PyTorch (ResNet18) and Streamlit

# Step 2: Import the required libraries
import streamlit as st
import torch
from torchvision import models
from PIL import Image
import pandas as pd
import time

# Step 1: Page title and layout
st.set_page_config(page_title="Image Classifier (ResNet18)", layout="centered")
st.title("Image Classification with ResNet18")
st.write("Upload a JPG or PNG image and the model will predict what is in it.")

# Step 3: Run on CPU only
device = torch.device("cpu")


# Step 4: Load pre-trained ResNet18 and set to evaluation mode
@st.cache_resource  # load the model only once so the app is faster
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model, weights


model, weights = load_model()

# Step 5: Recommended preprocessing for the ResNet18 weights
# (resize -> center crop 224x224 -> convert to tensor -> normalize)
preprocess = weights.transforms()
class_names = weights.meta["categories"]  # the 1000 ImageNet class names

# Step 6: User interface to upload an image
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Step 7: Convert image to tensor and run inference without gradients
    input_tensor = preprocess(image)       # shape: 3 x 224 x 224
    input_batch = input_tensor.unsqueeze(0).to(device)  # shape: 1 x 3 x 224 x 224

    start_time = time.time()               # start timer
    with torch.no_grad():
        output = model(input_batch)        # raw scores (logits), shape: 1 x 1000
    inference_ms = (time.time() - start_time) * 1000  # time in milliseconds

    # Step 8: Softmax to get probabilities, then take the top-5
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_index = torch.topk(probabilities, 5)

    names = []
    percents = []
    for i in range(5):
        names.append(class_names[top5_index[i].item()])
        percents.append(round(top5_prob[i].item() * 100, 2))

    results = pd.DataFrame({"Class": names, "Probability (%)": percents})

    st.subheader("Top-5 Predictions")
    st.table(results)

    # Step 9: Bar chart of the probabilities
    st.subheader("Prediction Probabilities")
    st.bar_chart(results.set_index("Class"))

    # Process path and model info
    with st.expander("Process path and model info"):
        st.write("Image \u2192 RGB \u2192 resize 256 \u2192 center crop 224 \u2192 normalize \u2192 "
                 "tensor [1, 3, 224, 224] \u2192 ResNet18 \u2192 1000 scores \u2192 softmax \u2192 top 5")
        st.write("Input tensor shape: " + str(tuple(input_batch.shape)))
        total_params = sum(p.numel() for p in model.parameters())
        st.write("Number of parameters: " + format(total_params, ","))
        st.write("Inference time (CPU): " + str(round(inference_ms, 1)) + " ms")
else:
    st.info("Please upload an image to start.")