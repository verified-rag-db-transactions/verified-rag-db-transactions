# docs/

## System diagram (D7)

![System diagram](system_diagram.png)

- `system_diagram.svg`: vector version (scales cleanly in the PDF).
- `system_diagram.png`: 3000 x 1860 export for the report.
- `system_diagram.py`: draws the SVG. Edit the boxes there when the system changes, then run
  `python docs/system_diagram.py` and re-export the PNG: open the SVG in a browser at 2x width and screenshot.

The top lane is built once and frozen (role A, plus the held-out test sets of role C). The bottom lane runs per
question on two Cloud Run services in europe-west1: `rag-app` (CPU, public Streamlit page holding the LLM key on
the server side) and `rag-llm` (vLLM + Qwen2.5-7B-Instruct on one L4). Colors follow the roles A/B/C/D.
