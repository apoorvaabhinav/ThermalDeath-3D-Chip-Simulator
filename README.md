# ThermalDeath: 3D Chip Simulator

**Predicting a chip's death using mathematics.**
**Live demo:** https://thermaldeath-3d-chip-simulator.onrender.com
A web app that simulates how heat spreads through a chip, using the heat equation.

## Built with
- Python and Flask
- NumPy and SciPy
- HTML frontend

## Run it locally

```bash
git clone https://github.com/apoorvaabhinav/ThermalDeath-3D-Chip-Simulator.git
cd ThermalDeath-3D-Chip-Simulator
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Project structure

```
app.py                Flask backend and simulation
templates/index.html  Web interface
validate.py           Validation script
requirements.txt      Dependencies
```