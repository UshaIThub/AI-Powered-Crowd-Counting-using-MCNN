import streamlit as st
import os
import tempfile
import cv2
import numpy as np
import pandas as pd

# Page config
st.set_page_config(page_title="Crowd Tools: YOLO or MCNN", layout="wide")

# Sidebar: mode selection
mode = st.sidebar.selectbox("Select Mode", ["MCNN Density Map", "YOLO Person Count"], index=0)

# Common uploader
uploaded_file = st.sidebar.file_uploader("Upload Image or Video", type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv"])
frame_skip = 5
if uploaded_file is not None and uploaded_file.type.startswith("video"):
    st.sidebar.subheader("Video Settings")
    frame_skip = st.sidebar.slider("Frame Skip", 1, 30, 5)

run_btn = st.sidebar.button("Run", type="primary")

# Alert configuration
ALERTS_ENABLED = True  # set to False to disable alerts
ALERT_THRESHOLD = 50  # integer threshold for high crowd alert

# Single alert placeholder so only the latest warning is visible
if 'alert_placeholder' not in st.session_state:
    st.session_state['alert_placeholder'] = st.empty()
alert_placeholder = st.session_state['alert_placeholder']

# Styles
st.markdown("""
<style>
.big-title { font-size: 2rem; font-weight: 700; margin-bottom: 0.5em; }
.result-count { font-size: 1.5rem; font-weight: 700; color: #27ae60; }
.section-header { font-size: 1.3rem; font-weight: 600; margin-top: 2em; margin-bottom: 0.5em; }
</style>
""", unsafe_allow_html=True)


if mode == "YOLO Person Count":
    import torch

    @st.cache_resource(show_spinner=True)
    def load_yolo_model():
        model = torch.hub.load('ultralytics/yolov5', 'custom', path='crowdhuman_yolov5m.pt', source='github')
        model.classes = [0]
        return model

    def count_people(results, frame):
        detections = results.xyxy[0]
        if detections is None or len(detections) == 0:
            return 0, frame
        detections = detections.cpu().numpy()
        count = 0
        for x1, y1, x2, y2, conf, cls in detections:
            if int(cls) != 0:
                continue
            count += 1
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Person", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return count, frame

    st.markdown('<div class="big-title">YOLO Person Counting</div>', unsafe_allow_html=True)
    if run_btn and uploaded_file is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False)
        tmp.write(uploaded_file.read())
        tmp.close()
        file_path = tmp.name
        try:
            yolo_model = load_yolo_model()
            if uploaded_file.type.startswith("image"):
                frame = cv2.imread(file_path)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = yolo_model(frame_rgb, size=640)
                count, annotated = count_people(results, frame_rgb)
                # Alert check
                if ALERTS_ENABLED and count >= ALERT_THRESHOLD:
                    alert_placeholder.warning(f"High crowd detected: {count}+", icon="⚠️")
                else:
                    alert_placeholder.empty()
                st.image(annotated, caption=f"Detected People: {count}", channels="RGB", use_column_width=True, output_format="PNG")
                st.markdown(f'<div class="result-count">Predicted People Count: {count}</div>', unsafe_allow_html=True)
            else:
                cap = cv2.VideoCapture(file_path)
                frame_placeholder = st.empty()
                count_placeholder = st.empty()
                frame_idx, processed = 0, 0
                t_series, c_series = [], []
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_idx += 1
                    if frame_idx % frame_skip != 0:
                        continue
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = yolo_model(frame_rgb, size=640)
                    count, annotated = count_people(results, frame_rgb)
                    # Alert check for video frames
                    if ALERTS_ENABLED and count >= ALERT_THRESHOLD:
                        alert_placeholder.warning(f"High crowd detected: {count}+", icon="⚠️")
                    else:
                        alert_placeholder.empty()
                    frame_placeholder.image(annotated, caption=f"Frame {frame_idx} | People: {count}", channels="RGB", output_format="PNG")
                    count_placeholder.markdown(f'<div class="result-count">People in Frame: {count}</div>', unsafe_allow_html=True)
                    processed += 1
                    t_now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if t_now is not None and t_now >= 0:
                        t_series.append(t_now)
                        c_series.append(count)
                cap.release()
                st.success(f"Processed {processed} frames.")
                st.balloons()
                if len(t_series) > 0:
                    st.markdown('<div class="section-header">People Over Time (YOLO)</div>', unsafe_allow_html=True)
                    df = pd.DataFrame({"time_s": t_series, "people": c_series}).set_index("time_s")
                    st.line_chart(df)
        finally:
            os.remove(file_path)

else:
    # MCNN Density Map mode (ported from streamlit.py)
    import albumentations as A
    import shutil
    import tensorflow as tf
    from keras.models import load_model

    # Minimal environment tweaks for reliability (mirroring streamlit.py where safe)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    metal_plugin_path = '/Users/jaychotaliya/Library/Python/3.9/lib/python/site-packages/tensorflow-plugins/libmetal_plugin.dylib'
    temp_plugin_path = None
    if os.path.exists(metal_plugin_path):
        try:
            temp_plugin_path = metal_plugin_path + '.temp'
            shutil.move(metal_plugin_path, temp_plugin_path)
        except Exception:
            pass

    try:
        model_options = {
            "Best Validation Loss": "MCNN_best_val_loss.keras",
            "Epoch 50": "MCNN_epoch_50.keras",
            "Epoch 150": "MCNN_epoch_150.keras",
            "Epoch 250 (Default)": "MCNN_epoch_250.keras"
        }
        selected_model_name = st.sidebar.selectbox(
            "Select MCNN Model",
            options=list(model_options.keys()),
            index=3
        )
        selected_model_file = model_options[selected_model_name]

        @st.cache_resource(show_spinner=True)
        def load_mcnn_model(path):
            return load_model(path)

        aug_val = A.Compose([
            A.Resize(768, 1024),
            A.Normalize((0.5), (0.5)),
        ], keypoint_params=A.KeypointParams(format='xy', angle_in_degrees=False))

        st.markdown('<div class="big-title">MCNN Density Map</div>', unsafe_allow_html=True)
        if run_btn and uploaded_file is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False)
            tmp.write(uploaded_file.read())
            tmp.close()
            file_path = tmp.name
            model = load_mcnn_model(selected_model_file)
            try:
                file_type = uploaded_file.type
                if file_type.startswith('image'):
                    image = cv2.imread(file_path, cv2.IMREAD_COLOR)
                    if image is None:
                        st.error("Could not read the image.")
                    else:
                        im_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        im_gray = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2GRAY)
                        augmented = aug_val(image=im_gray, keypoints=[])
                        processed = augmented['image']
                        im_input = tf.expand_dims(processed, axis=0)
                        im_input = tf.expand_dims(im_input, axis=-1)
                        predicted_dm = model(im_input)[0, :, :, 0].numpy()
                        predicted_count = np.sum(predicted_dm)
                        # Alert check
                        if ALERTS_ENABLED and predicted_count >= ALERT_THRESHOLD:
                            alert_placeholder.warning(f"High crowd detected: {predicted_count:.0f}+", icon="⚠️")
                        else:
                            alert_placeholder.empty()
                        dm_norm = cv2.normalize(predicted_dm, None, 0, 255, cv2.NORM_MINMAX)
                        dm_uint8 = dm_norm.astype(np.uint8)
                        dm_color = cv2.applyColorMap(dm_uint8, cv2.COLORMAP_JET)
                        dm_color = cv2.cvtColor(dm_color, cv2.COLOR_BGR2RGB)
                        dm_resized = cv2.resize(dm_color, (im_rgb.shape[1], im_rgb.shape[0]))
                        col1, col2 = st.columns(2)
                        with col1:
                            st.image(im_rgb, caption="Original Image", use_column_width=True)
                        with col2:
                            st.image(dm_resized, caption=f"Density Map (Count: {predicted_count:.2f})", use_column_width=True)
                        st.markdown(f'<div class="result-count">Predicted People Count: {predicted_count:.2f}</div>', unsafe_allow_html=True)
                else:
                    cap = cv2.VideoCapture(file_path)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_placeholder = st.empty()
                    count_placeholder = st.empty()
                    frame_count = 0
                    processed = 0
                    t_series, c_series = [], []
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame_count += 1
                        if frame_count % frame_skip != 0:
                            continue
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
                        try:
                            aug = aug_val(image=frame_gray, keypoints=[])
                            proc = aug['image']
                        except Exception as e:
                            st.warning(f"Augmentation error: {e}")
                            continue
                        frame_input = tf.expand_dims(proc, axis=0)
                        frame_input = tf.expand_dims(frame_input, axis=-1)
                        predicted_dm = model(frame_input)[0, :, :, 0].numpy()
                        predicted_count = np.sum(predicted_dm)
                        # Alert check for video frames
                        if ALERTS_ENABLED and predicted_count >= ALERT_THRESHOLD:
                            alert_placeholder.warning(f"High crowd detected: {predicted_count:.0f}+", icon="⚠️")
                        else:
                            alert_placeholder.empty()
                        dm_norm = cv2.normalize(predicted_dm, None, 0, 255, cv2.NORM_MINMAX)
                        dm_uint8 = dm_norm.astype(np.uint8)
                        dm_color = cv2.applyColorMap(dm_uint8, cv2.COLORMAP_JET)
                        dm_color = cv2.cvtColor(dm_color, cv2.COLOR_BGR2RGB)
                        dm_resized = cv2.resize(dm_color, (frame_rgb.shape[1], frame_rgb.shape[0]))
                        combined = np.hstack((frame_rgb, dm_resized))
                        frame_placeholder.image(combined, caption=f"Frame {frame_count} | Count: {predicted_count:.2f}", channels="RGB")
                        count_placeholder.markdown(f'<div class="result-count">Predicted People Count: {predicted_count:.2f}</div>', unsafe_allow_html=True)
                        processed += 1
                        t_now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                        if t_now is not None and t_now >= 0:
                            t_series.append(t_now)
                            c_series.append(float(predicted_count))
                    cap.release()
                    st.success(f"Processed {processed} frames.")
                    st.balloons()
                    if len(t_series) > 0:
                        st.markdown('<div class="section-header">People Over Time (MCNN)</div>', unsafe_allow_html=True)
                        df = pd.DataFrame({"time_s": t_series, "people": c_series}).set_index("time_s")
                        st.line_chart(df)
            finally:
                os.remove(file_path)
    finally:
        if temp_plugin_path and os.path.exists(temp_plugin_path):
            try:
                shutil.move(temp_plugin_path, metal_plugin_path)
            except Exception:
                pass
