# PaperScan

A small Streamlit app that straightens a photo of a single paper page, improves
its contrast, and lets you download the result as a PNG.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload a JPG, PNG, or WebP image. The app looks for the largest clear four-sided
page outline; if detection fails, or the outline needs correction, enable
**Adjust page corners manually** and position the four corners using the
horizontal and vertical sliders. Choose grayscale or black-and-white output,
adjust contrast, then download the scan.
