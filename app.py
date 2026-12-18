import hashlib

import cv2
import numpy as np
import streamlit as st

from scanner import detect_document_corners, scan_document


st.set_page_config(page_title="PaperScan", page_icon="📄", layout="centered")
st.title("PaperScan")
st.write("Turn a photo of a page into a clean, flat scan.")

uploaded_file = st.file_uploader(
    "Choose a document photo", type=("jpg", "jpeg", "png", "webp")
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    image_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
    decoded = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if decoded is None:
        st.error("This image could not be opened. Try a JPG, PNG, or WebP image.")
    else:
        height, width = decoded.shape[:2]
        detected = detect_document_corners(decoded)
        detected_ok = detected is not None
        if detected is None:
            detected = np.array(
                [
                    [0.05 * width, 0.05 * height],
                    [0.95 * width, 0.05 * height],
                    [0.95 * width, 0.95 * height],
                    [0.05 * width, 0.95 * height],
                ],
                dtype=np.float32,
            )

        st.image(
            cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB),
            caption=f"Original photo ({width} × {height})",
            width="stretch",
        )
        if detected_ok:
            st.success("Page outline detected. Adjust the corners if needed.")
        else:
            st.warning("Could not confidently find the page. Set its four corners below.")

        use_manual = st.checkbox(
            "Adjust page corners manually",
            value=not detected_ok,
            key=f"manual-{image_hash}",
        )
        corners = detected.copy()
        if use_manual:
            st.caption("Set each corner as a percentage of the original image dimensions.")
            corner_names = ("Top-left", "Top-right", "Bottom-right", "Bottom-left")
            for index, name in enumerate(corner_names):
                x_col, y_col = st.columns(2)
                corners[index, 0] = (
                    x_col.slider(
                        f"{name} — horizontal",
                        min_value=0,
                        max_value=100,
                        value=int(round(detected[index, 0] * 100 / width)),
                        key=f"x-{image_hash}-{index}",
                    )
                    * width
                    / 100
                )
                corners[index, 1] = (
                    y_col.slider(
                        f"{name} — vertical",
                        min_value=0,
                        max_value=100,
                        value=int(round(detected[index, 1] * 100 / height)),
                        key=f"y-{image_hash}-{index}",
                    )
                    * height
                    / 100
                )

        mode = st.selectbox("Scan style", ("Grayscale", "Black and white"))
        contrast = st.slider("Contrast", min_value=1.0, max_value=4.0, value=2.0, step=0.1)

        try:
            scanned = scan_document(decoded, corners, mode=mode, contrast=contrast)
            st.subheader("Scanned result")
            st.image(
                scanned,
                caption=f"{scanned.shape[1]} × {scanned.shape[0]}",
                width="stretch",
            )
            success, encoded = cv2.imencode(".png", scanned)
            if not success:
                st.error("The scan could not be encoded for download.")
            else:
                st.download_button(
                    "Download scan",
                    data=encoded.tobytes(),
                    file_name="scanned-document.png",
                    mime="image/png",
                )
        except (ValueError, cv2.error) as error:
            st.error(f"Could not create the scan: {error}")
