"""Compare the simulator with published measurements (steady state, 25 C)."""
import app

# (label, watts, measured C). i9-14900K, Noctua NH-U14S air cooler.
# TechPowerUp figures: gaming power is a multi-game average, while the
# temperature is from a gaming test, so treat the pairs as approximate.
CALIBRATE = ("14900K stock, gaming", 144.0, 81.0)
TEST = ("14900K 125 W limit, gaming", 106.0, 62.0)  # 81 C minus 19 C

chip = app.CHIP_DATABASE["intel_i9_14900k"]


def predict(watts, resistance):
    app.COOLER_RESISTANCE["air"] = resistance
    scale = watts / chip["power"]
    spots = [{**h, "power": h["power"] * scale} for h in chip["hotspots"]]
    data = {**chip, "power": watts, "hotspots": spots,
            "duration_seconds": 3600, "cooling_mode": "air", "ambient": 25.0}
    return app.simulate_3d(data)["final_max_temperature"]


def show(title, resistance):
    print(title, f"(cooler = {resistance:.3f} K/W)")
    for label, watts, measured in (CALIBRATE, TEST):
        t = predict(watts, resistance)
        print(f"  {label}: model {t:.1f} C, measured {measured:.0f} C, "
              f"error {t - measured:+.1f} C")


original = app.COOLER_RESISTANCE["air"]
show("Before calibration", original)

# Temperature is linear in cooler resistance (very nearly), so two
# runs are enough to solve for the value that fits the first point.
t1, t2 = predict(CALIBRATE[1], 0.10), predict(CALIBRATE[1], 0.20)
fitted = 0.10 + (CALIBRATE[2] - t1) * 0.10 / (t2 - t1)
show("After calibrating on the first point only", fitted)
app.COOLER_RESISTANCE["air"] = original