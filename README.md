# DisasterAI — Agentic AI-Powered Disaster Assessment & Emergency Response

**PromptWars × TechSpark** prototype aligned with **ISRO's Disaster Management Support Programme (DMSP)** and **NavIC (IRNSS)** for urban flood response in **Velachery / Pallikaranai, Chennai (~12.97°N, 80.22°E)**.

## Architecture & Pipeline

| Stage | Module | Capabilities |
| :--- | :--- | :--- |
| **1. Satellite Flood Mapping** | `disasterai/satellite/` | Sentinel-1 SAR (`COPERNICUS/S1_GRD`, IW/VV) speckle filtering, dB change detection, JRC permanent water (>80%) & SRTM slope (>5°) masking, optional Sentinel-2 NDWI, plus offline GeoJSON fallback |
| **2. Geospatial Context** | `disasterai/context/` | OSM drive road graph (`osmnx`/`networkx`) with `impassable=True` flood-edge masking, critical facilities (`hospital`, `clinic`, `school`, `shelter`, `fire_station`, `police`), and WorldPop 100 m (`-99999` nodata masked) + CSV fallback |
| **3. Agentic Decision Support** | `disasterai/agents/` | LangGraph workflow (`assessor` -> `prioritizer` -> `logistics` -> `explainer`): H3 res-9 aggregation in `EPSG:32644` (IST), deterministic priority scoring, flood-masked `networkx` shortest-path routing (`boat_or_air` vs `road`), greedy NDRF/SDRF/108 allocation, and grounded `gemini-3.8-flash` explanations |
| **4. UAV Telemetry, Georef & Demo** | `disasterai/telemetry/`, `georef/`, `export.py`, `evaluate.py`, `demo/` | DJI `.srt` + NavIC (`7 IRNSS satellites`, `L5+S` ionospheric correction) pinhole georeferencing, GeoJSON/CSV export, GPS (`5.0 m`) vs NavIC+GPS (`1.8 m`) evaluation against the **<= 10 m** target, and end-to-end Chennai mission generator |
| **5. Edge Benchmarking** | `disasterai/benchmark/` | ONNX Runtime CPU latency/FPS benchmark (`onnx_bench.py`) and NVIDIA Jetson Orin Nano FP16/INT8 `trtexec` deployment guide (`JETSON_TENSORRT.md`) |
| **6. Command Dashboard** | `frontend/` | React 19 + TypeScript + Vite + Google Maps / Leaflet fallback + Grounded `gemini-3.8-flash` Commander Q&A + one-click GeoJSON/CSV/Dispatch export |

## Quickstart

### Python Pipeline & Tests

```bash
# Generate end-to-end Chennai (Velachery / Pallikaranai) mission
python -m disasterai.demo.generate_chennai_mission --out-dir demo_mission/

# Run all unit tests
python -m unittest discover -s tests -v

# Run ONNX CPU edge benchmark
python -m disasterai.benchmark.onnx_bench --iters 50
```

### Command Dashboard (`frontend/`)

```bash
cd frontend
npm install
npm run build
npm run dev
```

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the 3-minute judge demo script and deliverable mapping.
