import streamlit as st
import cv2
from ultralytics import YOLO
import time

# -----------------------------------------
# Page Configuration
# -----------------------------------------
st.set_page_config(
    page_title="AI Object Detection & Tracking",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------------------
# Title
# -----------------------------------------
st.title("🤖 AI Object Detection & Tracking")
st.write("Real-time object detection and tracking using YOLO and OpenCV.")

# -----------------------------------------
# Load YOLO Model
# -----------------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

# -----------------------------------------
# Sidebar
# -----------------------------------------
st.sidebar.header("⚙️ Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.4,
    step=0.05
)

start_camera = st.sidebar.button("📷 Start Webcam")

stop_camera = st.sidebar.button("⛔ Stop Webcam")

# -----------------------------------------
# Session State
# -----------------------------------------
if "running" not in st.session_state:
    st.session_state.running = False

if start_camera:
    st.session_state.running = True

if stop_camera:
    st.session_state.running = False

# -----------------------------------------
# Camera Display
# -----------------------------------------
frame_placeholder = st.empty()

# -----------------------------------------
# Start Webcam
# -----------------------------------------
if st.session_state.running:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Could not access the webcam.")
    else:

        st.info("📷 Webcam is running. Click 'Stop Webcam' in the sidebar to stop.")

        while st.session_state.running:

            success, frame = cap.read()

            if not success:
                st.error("❌ Could not read webcam frame.")
                break

            # YOLO tracking
            results = model.track(
                frame,
                persist=True,
                conf=confidence,
                tracker="bytetrack.yaml",
                verbose=False
            )

            # Draw bounding boxes and tracking IDs
            annotated_frame = results[0].plot()

            # Convert BGR → RGB
            annotated_frame = cv2.cvtColor(
                annotated_frame,
                cv2.COLOR_BGR2RGB
            )

            # Display frame
            frame_placeholder.image(
                annotated_frame,
                channels="RGB",
                use_container_width=True
            )

            time.sleep(0.01)

        cap.release()

else:

    st.info(
        "👈 Click **Start Webcam** in the sidebar to begin object detection."
    )

# -----------------------------------------
# Project Information
# -----------------------------------------
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🤖 Model")
    st.write("YOLO11n")

with col2:
    st.subheader("🎯 Detection")
    st.write("Real-time Object Detection")

with col3:
    st.subheader("🔢 Tracking")
    st.write("ByteTrack")