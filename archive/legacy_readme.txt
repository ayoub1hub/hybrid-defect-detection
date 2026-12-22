WOODDEFECT AI — PRO STREAMLIT INTERFACE

1. Extract this ZIP.
2. Copy app.py and requirements-streamlit.txt into the root of:
   hybrid-defect-detection/
   (same level as best.pt, data/, runs/, scripts/)
3. Keep your existing project requirements.txt; merge the four dependencies
   from requirements-streamlit.txt if they are not already installed.
4. Start Streamlit once using your preferred Streamlit launcher/terminal:
   streamlit run app.py

After the app opens in your browser, upload images, change inference settings,
run detections, inspect results, and export annotated PNG / CSV from the UI.

Model discovery:
- best.pt in project root (recommended)
- common Ultralytics runs/.../weights/best.pt locations
- if not found, upload a .pt checkpoint from the sidebar.

The app runs inference only. It does not resume or modify training.
