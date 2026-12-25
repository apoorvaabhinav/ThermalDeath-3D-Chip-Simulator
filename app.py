from flask import Flask, render_template, request, jsonify
import os
import math
import numpy as np

from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import factorized

app = Flask(__name__)

# ------------------------------------------------------------
# THERMALDEATH: LAYERED CHIP + PACKAGE + COOLER MODEL
# ------------------------------------------------------------
# The model contains:
#   1. Silicon die
#   2. Thermal interface material (TIM)
#   3. Copper integrated heat spreader (IHS)
#   4. Aluminium cooler base
#
# Heat is generated ONLY inside the silicon die.
# It then travels through the package layers to the cooler.
#
# This is a simplified educational 3D model, not a validated
# manufacturer-specific thermal design tool.
# ------------------------------------------------------------

NX = 15
NY = 15
DIE_LAYERS = 9
TIM_LAYERS = 1
IHS_LAYERS = 3
COOLER_LAYERS = 2

NZ = DIE_LAYERS + TIM_LAYERS + IHS_LAYERS + COOLER_LAYERS
MAX_HOTSPOTS = 100

# Package layer definitions.
# Thicknesses are illustrative typical-scale assumptions.
LAYERS = [
    {
        "name": "silicon_die",
        "thickness_m": None,  # supplied by user
        "k": 130.0,
        "rho": 2330.0,
        "cp": 700.0,
        "count": DIE_LAYERS
    },
    {
        "name": "thermal_interface_material",
        "thickness_m": 0.00010,
        "k": 4.0,
        "rho": 2500.0,
        "cp": 1000.0,
        "count": TIM_LAYERS
    },
    {
        "name": "copper_heat_spreader",
        "thickness_m": 0.0020,
        "k": 390.0,
        "rho": 8960.0,
        "cp": 385.0,
        "count": IHS_LAYERS
    },
    {
        "name": "aluminium_cooler_base",
        "thickness_m": 0.0040,
        "k": 205.0,
        "rho": 2700.0,
        "cp": 900.0,
        "count": COOLER_LAYERS
    }
]

# Contact resistance at the interfaces, in m² K/W.
# These are assumptions, not measurements for a particular CPU.
INTERFACE_RESISTANCE = {
    ("silicon_die", "thermal_interface_material"): 2.0e-6,
    ("thermal_interface_material", "copper_heat_spreader"): 2.0e-6,
    ("copper_heat_spreader", "aluminium_cooler_base"): 5.0e-6
}

# Effective cooler-to-environment thermal resistance, K/W.
# This represents the cooler as a whole, including its fins or
# cold plate. It is NOT a universal property of air or water.
COOLER_RESISTANCE = {
    "passive": 1.50,
    "air": 0.25,
    "liquid": 0.08
}

# Example presets. Die dimensions and hotspot layouts are
# illustrative; they are not manufacturer floorplans.
CHIP_DATABASE = {
    "intel_i9_14900k": {
        "name": "Intel Core i9-14900K",
        "manufacturer": "Intel",
        "category": "Desktop CPU",
        "width": 20.0,
        "thickness": 0.5,
        "power": 125.0,
        "threshold": 100.0,
        "conductivity": 130.0,
        "density": 2330.0,
        "specific_heat": 700.0,
        "hotspots": [
            {"name": "P-Core Cluster", "x": -4, "y": 3,
             "z": 0.25, "radius": 2, "power": 30},
            {"name": "E-Core Cluster", "x": 4, "y": 3,
             "z": 0.25, "radius": 2, "power": 22},
            {"name": "Cache Region", "x": 0, "y": 0,
             "z": 0.25, "radius": 2.5, "power": 18},
            {"name": "Graphics Region", "x": -4, "y": -3,
             "z": 0.25, "radius": 1.5, "power": 10},
            {"name": "Memory Controller", "x": 4, "y": -3,
             "z": 0.25, "radius": 1.5, "power": 8}
        ]
    },

    "amd_ryzen_9_9950x": {
        "name": "AMD Ryzen 9 9950X",
        "manufacturer": "AMD",
        "category": "Desktop CPU",
        "width": 20.0,
        "thickness": 0.5,
        "power": 170.0,
        "threshold": 95.0,
        "conductivity": 130.0,
        "density": 2330.0,
        "specific_heat": 700.0,
        "hotspots": [
            {"name": "CCD 1", "x": -4, "y": 3,
             "z": 0.25, "radius": 2, "power": 35},
            {"name": "CCD 2", "x": 4, "y": 3,
             "z": 0.25, "radius": 2, "power": 35},
            {"name": "I/O Die", "x": 0, "y": -3,
             "z": 0.25, "radius": 2, "power": 25},
            {"name": "Cache Region 1", "x": -4, "y": -2,
             "z": 0.25, "radius": 1.5, "power": 20},
            {"name": "Cache Region 2", "x": 4, "y": -2,
             "z": 0.25, "radius": 1.5, "power": 20}
        ]
    },

    "nvidia_rtx_4090": {
        "name": "NVIDIA GeForce RTX 4090",
        "manufacturer": "NVIDIA",
        "category": "Desktop GPU",
        "width": 20.0,
        "thickness": 0.5,
        "power": 450.0,
        "threshold": 90.0,
        "conductivity": 130.0,
        "density": 2330.0,
        "specific_heat": 700.0,
        "hotspots": [
            {"name": "Compute Cluster 1", "x": -5, "y": 3,
             "z": 0.25, "radius": 2, "power": 75},
            {"name": "Compute Cluster 2", "x": 5, "y": 3,
             "z": 0.25, "radius": 2, "power": 75},
            {"name": "Compute Cluster 3", "x": -5, "y": -3,
             "z": 0.25, "radius": 2, "power": 75},
            {"name": "Compute Cluster 4", "x": 5, "y": -3,
             "z": 0.25, "radius": 2, "power": 75},
            {"name": "Memory Region", "x": 0, "y": 0,
             "z": 0.25, "radius": 2, "power": 60}
        ]
    }
}


# ------------------------------------------------------------
# Additional chips. Power is the published rating where known.
# Die widths are the side of a square with roughly the same
# silicon area. Hotspot layouts are illustrative estimates.
# ------------------------------------------------------------
def _preset(name, maker, category, width, power, threshold, blocks):
    """blocks: (name, x, y, radius, power)"""
    return {
        "name": name, "manufacturer": maker, "category": category,
        "width": width, "thickness": 0.5, "power": power,
        "threshold": threshold, "conductivity": 130.0,
        "density": 2330.0, "specific_heat": 700.0,
        "hotspots": [
            {"name": n, "x": x, "y": y, "z": 0.25,
             "radius": r, "power": w}
            for n, x, y, r, w in blocks
        ]
    }


CHIP_DATABASE.update({
    # 125 W base power (250 W maximum turbo); Tjmax 105 C.
    "intel_ultra_9_285k": _preset(
        "Intel Core Ultra 9 285K", "Intel", "Desktop CPU",
        15.6, 125.0, 105.0,
        [("P-Cores", -3, 3, 2, 40), ("E-Cores", 3, 3, 2, 30),
         ("Graphics", 0, -4, 1.5, 10)]),

    # 170 W TDP; Tjmax 95 C.
    "amd_ryzen_9_9950x3d": _preset(
        "AMD Ryzen 9 9950X3D", "AMD", "Desktop CPU",
        16.2, 170.0, 95.0,
        [("CCD 1 (3D cache)", -4, 3, 2, 55), ("CCD 2", 4, 3, 2, 60),
         ("I/O Die", 0, -3, 2, 20)]),

    # 575 W graphics power; 90 C maximum; about 750 mm2.
    "nvidia_rtx_5090": _preset(
        "NVIDIA GeForce RTX 5090", "NVIDIA", "Desktop GPU",
        27.4, 575.0, 90.0,
        [("Compute 1", -7, 6, 3, 100), ("Compute 2", 7, 6, 3, 100),
         ("Compute 3", -7, -6, 3, 100), ("Compute 4", 7, -6, 3, 100),
         ("Memory Interface", 0, 0, 3, 75)]),

    # 700 W (SXM); about 814 mm2. Threshold is an assumption.
    "nvidia_h100_sxm": _preset(
        "NVIDIA H100 SXM", "NVIDIA", "Data Centre GPU",
        28.5, 700.0, 90.0,
        [("Compute 1", -7, 7, 3.5, 140), ("Compute 2", 7, 7, 3.5, 140),
         ("Compute 3", -7, -7, 3.5, 140), ("Compute 4", 7, -7, 3.5, 140)]),

    # 1000 W; two large dies, area estimated. Threshold is an assumption.
    "nvidia_b200": _preset(
        "NVIDIA B200", "NVIDIA", "Data Centre GPU",
        40.0, 1000.0, 90.0,
        [("Die 1 Upper", -10, 8, 5, 200), ("Die 1 Lower", -10, -8, 5, 200),
         ("Die 2 Upper", 10, 8, 5, 200), ("Die 2 Lower", 10, -8, 5, 200)]),
})


def get_duration_seconds(data):
    """Accept seconds, minutes or hours from the frontend."""
    if "duration_seconds" in data:
        return float(data["duration_seconds"])

    duration = float(data.get("duration", 1.0))
    unit = str(data.get("duration_unit", "seconds")).lower()

    if unit in ("minute", "minutes", "min", "mins"):
        return duration * 60.0
    if unit in ("hour", "hours", "hr", "hrs"):
        return duration * 3600.0

    return duration


def get_cooling_mode(data):
    """Accept either cooling_mode or a text cooling selection."""
    value = data.get("cooling_mode", data.get("cooling", "air"))

    if isinstance(value, (int, float)):
        # Compatibility with older numeric cooling inputs.
        if value < 30:
            return "passive"
        if value < 500:
            return "air"
        return "liquid"

    value = str(value).strip().lower()

    if "liquid" in value or "water" in value:
        return "liquid"
    if "passive" in value or "none" in value:
        return "passive"
    if "air" in value or "fan" in value:
        return "air"

    if value in COOLER_RESISTANCE:
        return value

    raise ValueError("Choose passive, air, or liquid cooling.")


def build_stack(die_thickness_m):
    """Create the vertical material layers and their properties."""
    layer_names = []
    dz = []
    conductivity = []
    density = []
    specific_heat = []

    for layer in LAYERS:
        thickness = (
            die_thickness_m
            if layer["thickness_m"] is None
            else layer["thickness_m"]
        )

        count = layer["count"]
        cell_thickness = thickness / count

        for _ in range(count):
            layer_names.append(layer["name"])
            dz.append(cell_thickness)
            conductivity.append(layer["k"])
            density.append(layer["rho"])
            specific_heat.append(layer["cp"])

    return (
        np.array(layer_names, dtype=object),
        np.array(dz, dtype=float),
        np.array(conductivity, dtype=float),
        np.array(density, dtype=float),
        np.array(specific_heat, dtype=float)
    )


def node_index(k, j, i):
    return (k * NY + j) * NX + i


def build_conduction_matrix(dx, dy, dz, k_z, layer_names,
                            cooler_resistance):
    """
    Build a 3D finite-volume conductance matrix.

    Adjacent material layers are connected using the series
    resistance of their half-cells plus interface resistance.
    The top cooler face connects to ambient through the
    selected effective cooler thermal resistance.
    """
    total_nodes = NX * NY * NZ

    rows = []
    cols = []
    values = []

    diagonal = np.zeros(total_nodes, dtype=float)

    face_x = dy * dz
    face_y = dx * dz
    cell_area = dx * dy

    def add_connection(a, b, conductance):
        diagonal[a] += conductance
        diagonal[b] += conductance

        rows.extend([a, b])
        cols.extend([b, a])
        values.extend([-conductance, -conductance])

    # X-direction conduction.
    for k in range(NZ):
        for j in range(NY):
            for i in range(NX - 1):
                a = node_index(k, j, i)
                b = node_index(k, j, i + 1)

                k1 = k_z[k]
                conductance = k1 * face_x[k] / dx
                add_connection(a, b, conductance)

    # Y-direction conduction.
    for k in range(NZ):
        for j in range(NY - 1):
            for i in range(NX):
                a = node_index(k, j, i)
                b = node_index(k, j + 1, i)

                k1 = k_z[k]
                conductance = k1 * face_y[k] / dy
                add_connection(a, b, conductance)

    # Z-direction conduction, including material interfaces.
    for k in range(NZ - 1):
        name1 = layer_names[k]
        name2 = layer_names[k + 1]

        contact_r = INTERFACE_RESISTANCE.get(
            (name1, name2), 0.0
        )

        resistance_per_area = (
            dz[k] / (2.0 * k_z[k])
            + contact_r
            + dz[k + 1] / (2.0 * k_z[k + 1])
        )

        conductance = cell_area / resistance_per_area

        for j in range(NY):
            for i in range(NX):
                a = node_index(k, j, i)
                b = node_index(k + 1, j, i)
                add_connection(a, b, conductance)

    # Cooler boundary on the TOP face only.
    # The effective resistance is spread over the cooler footprint.
    cooler_area = (NX * dx) * (NY * dy)
    h_effective = 1.0 / (cooler_resistance * cooler_area)
    top_conductance = h_effective * cell_area

    ambient_vector = np.zeros(total_nodes, dtype=float)

    for j in range(NY):
        for i in range(NX):
            a = node_index(NZ - 1, j, i)
            diagonal[a] += top_conductance
            ambient_vector[a] = top_conductance

    rows.extend(range(total_nodes))
    cols.extend(range(total_nodes))
    values.extend(diagonal.tolist())

    matrix = coo_matrix(
        (values, (rows, cols)),
        shape=(total_nodes, total_nodes)
    ).tocsc()

    return matrix, ambient_vector


def make_time_points(duration):
    """Use detailed early-time steps and stable implicit later steps."""
    if duration <= 10.0:
        return np.linspace(0.0, duration, 101)

    early_end = min(10.0, duration)
    early = np.linspace(0.0, early_end, 61)

    if duration <= early_end:
        return early

    late = np.geomspace(early_end, duration, 41)[1:]
    return np.concatenate((early, late))


def simulate_3d(data):
    try:
        width_mm = float(data["width"])
        thickness_mm = float(data["thickness"])
        total_power = float(data["power"])
        ambient = float(data.get("ambient", 25.0))
        threshold = float(data["threshold"])
        duration = get_duration_seconds(data)

        die_k = float(data.get("conductivity", 130.0))
        die_rho = float(data.get("density", 2330.0))
        die_cp = float(data.get("specific_heat", 700.0))

    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing or invalid input: " + str(exc))

    cooling_mode = get_cooling_mode(data)
    cooler_resistance = COOLER_RESISTANCE[cooling_mode]

    values = [
        width_mm, thickness_mm, total_power, ambient, threshold,
        duration, die_k, die_rho, die_cp
    ]

    if not np.all(np.isfinite(values)):
        raise ValueError("All inputs must be finite numbers.")

    if not 1.0 <= width_mm <= 100.0:
        raise ValueError("Die width must be between 1 and 100 mm.")
    if not 0.05 <= thickness_mm <= 5.0:
        raise ValueError("Die thickness must be between 0.05 and 5 mm.")
    if not 0 < total_power <= 5000:
        raise ValueError("Power must be between 0 and 5000 W.")
    if not 0 < duration <= 86400:
        raise ValueError("Duration must be between 0 and 24 hours.")
    if threshold <= ambient:
        raise ValueError("Threshold must be above ambient temperature.")
    if min(die_k, die_rho, die_cp) <= 0:
        raise ValueError("Silicon properties must be positive.")

    # The modelled package footprint is larger than the silicon die.
    # This allows the heat spreader and cooler base to spread heat.
    package_width_mm = max(2.0 * width_mm, 40.0)
    package_width = package_width_mm / 1000.0

    dx = package_width / NX
    dy = package_width / NY

    die_thickness = thickness_mm / 1000.0

    layer_names, dz, k_z, rho_z, cp_z = build_stack(die_thickness)

    # Override silicon properties with the user's selected values.
    k_z[:DIE_LAYERS] = die_k
    rho_z[:DIE_LAYERS] = die_rho
    cp_z[:DIE_LAYERS] = die_cp

    z_centres_m = np.cumsum(dz) - dz / 2.0
    z_centres_mm = z_centres_m * 1000.0

    x = (
        (np.arange(NX) + 0.5) * dx * 1000.0
        - package_width_mm / 2.0
    )
    y = (
        (np.arange(NY) + 0.5) * dy * 1000.0
        - package_width_mm / 2.0
    )

    X, Y = np.meshgrid(x, y)

    # Cell heat capacity in joules per kelvin.
    cell_volume = dx * dy * dz[:, None, None]
    capacity = np.broadcast_to(
        rho_z[:, None, None]
        * cp_z[:, None, None]
        * cell_volume,
        (NZ, NY, NX)
    ).ravel()

    # --------------------------------------------------------
    # POWER GENERATION: ONLY INSIDE THE SILICON DIE
    # --------------------------------------------------------
    q_power = np.zeros((NZ, NY, NX), dtype=float)

    die_mask_xy = (
        (np.abs(X) <= width_mm / 2.0)
        & (np.abs(Y) <= width_mm / 2.0)
    )

    die_mask = np.zeros((DIE_LAYERS, NY, NX), dtype=bool)
    die_mask[:] = die_mask_xy

    die_cell_volume = (
        dx * dy * dz[:DIE_LAYERS, None, None]
    )

    hotspots = data.get("hotspots", [])
    if hotspots is None:
        hotspots = []

    if not isinstance(hotspots, list):
        raise ValueError("Hotspots must be a list.")

    if len(hotspots) > MAX_HOTSPOTS:
        raise ValueError("Maximum 100 hotspots allowed.")

    clean_hotspots = []
    hotspot_power = 0.0

    z_die = z_centres_mm[:DIE_LAYERS]

    for index, item in enumerate(hotspots):
        try:
            hx = float(item["x"])
            hy = float(item["y"])
            hz = float(item.get("z", thickness_mm / 2.0))
            radius = float(item["radius"])
            hp = float(item["power"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid hotspot {index + 1}: {exc}"
            )

        if not np.all(np.isfinite([hx, hy, hz, radius, hp])):
            raise ValueError(
                f"Hotspot {index + 1} has a non-finite value."
            )

        if abs(hx) > width_mm / 2 or abs(hy) > width_mm / 2:
            raise ValueError(
                f"Hotspot {index + 1} is outside the die in X/Y."
            )

        if not 0 <= hz <= thickness_mm:
            raise ValueError(
                f"Hotspot {index + 1} is outside the die in Z."
            )

        if radius <= 0 or hp < 0:
            raise ValueError(
                f"Hotspot {index + 1} needs positive radius "
                "and non-negative power."
            )

        hotspot_power += hp

        clean_hotspots.append({
            "name": str(item.get("name", f"Hotspot {index + 1}")),
            "x": hx,
            "y": hy,
            "z": hz,
            "radius": radius,
            "power": hp
        })

        if hp == 0:
            continue

        sigma_z = max(thickness_mm / 4.0, 0.02)

        weights = np.zeros((DIE_LAYERS, NY, NX), dtype=float)

        for iz in range(DIE_LAYERS):
            weights[iz] = np.exp(
                -0.5 * (
                    ((X - hx) / radius) ** 2
                    + ((Y - hy) / radius) ** 2
                    + ((z_die[iz] - hz) / sigma_z) ** 2
                )
            )

        weights *= die_mask

        # Normalize so the hotspot deposits exactly hp watts.
        normalization = float(
            np.sum(weights * die_cell_volume)
        )

        if normalization <= 0:
            raise ValueError(
                f"Hotspot {index + 1} could not be placed."
            )

        q_power[:DIE_LAYERS] += (
            hp * weights / normalization
        )

    if hotspot_power > total_power + 1e-8:
        raise ValueError(
            "The sum of hotspot powers cannot exceed total chip power."
        )

    # Remaining power is distributed uniformly over the silicon die.
    background_power = total_power - hotspot_power

    die_volume = float(np.sum(die_cell_volume * die_mask))

    if background_power > 0:
        q_power[:DIE_LAYERS] += (
            background_power * die_mask / die_volume
        )

    # q_power is in W/m^3; multiply by cell volume to get watts.
    power_vector = (q_power * cell_volume).ravel()

    # --------------------------------------------------------
    # BUILD THE 3D PACKAGE CONDUCTION MODEL
    # --------------------------------------------------------
    K, ambient_conductance = build_conduction_matrix(
        dx, dy, dz, k_z, layer_names, cooler_resistance
    )

    C_over_dt = None
    points = make_time_points(duration)

    # Initial temperature everywhere is ambient.
    temperature = np.full(NX * NY * NZ, ambient, dtype=float)

    times = [0.0]
    die_peak_history = [ambient]
    package_peak_history = [ambient]
    crossing_time = None

    identity = eye(NX * NY * NZ, format="csc")
    factor_cache = {}

    for step in range(1, len(points)):
        dt = float(points[step] - points[step - 1])

        # Implicit transient heat equation:
        # (C/dt + K) T_new =
        # (C/dt) T_old + P + G_ambient * T_ambient
        key = round(dt, 12)

        if key not in factor_cache:
            C_over_dt = capacity / dt

            system = (
                diags(C_over_dt, format="csc") + K
            ).tocsc()

            factor_cache[key] = factorized(system)

        rhs = (
            (capacity / dt) * temperature
            + power_vector
            + ambient_conductance * ambient
        )

        temperature = factor_cache[key](rhs)

        volume_now = temperature.reshape((NZ, NY, NX))

        die_peak = float(
            np.max(volume_now[:DIE_LAYERS])
        )
        package_peak = float(np.max(volume_now))

        current_time = float(points[step])

        times.append(current_time)
        die_peak_history.append(die_peak)
        package_peak_history.append(package_peak)

        if crossing_time is None and die_peak >= threshold:
            previous_t = times[-2]
            previous_temp = die_peak_history[-2]

            if die_peak > previous_temp:
                fraction = (
                    (threshold - previous_temp)
                    / (die_peak - previous_temp)
                )
                crossing_time = (
                    previous_t + fraction * (current_time - previous_t)
                )
            else:
                crossing_time = current_time

    final_volume = temperature.reshape((NZ, NY, NX))

    # Find the hottest location INSIDE the silicon die.
    local_die = final_volume[:DIE_LAYERS]
    iz, iy, ix = np.unravel_index(
        np.argmax(local_die), local_die.shape
    )

    rounded_volume = np.round(final_volume, 3)

    # Existing frontend response keys are retained.
    return {
        "max_temperature": round(max(die_peak_history), 3),
        "final_max_temperature": round(
            float(np.max(final_volume[:DIE_LAYERS])), 3
        ),
        "package_max_temperature": round(
            float(np.max(final_volume)), 3
        ),
        "crossing_time": (
            round(float(crossing_time), 5)
            if crossing_time is not None else None
        ),
        "threshold": threshold,
        "duration_seconds": duration,
        "cooling_mode": cooling_mode,
        "cooler_thermal_resistance_k_w": cooler_resistance,
        "status": (
            "THRESHOLD REACHED"
            if crossing_time is not None
            else "WITHIN THRESHOLD"
        ),

        "time": [round(float(t), 6) for t in times],
        "times": [round(float(t), 6) for t in times],
        "temperature_series": [
            round(float(t), 3) for t in die_peak_history
        ],
        "package_temperature_series": [
            round(float(t), 3) for t in package_peak_history
        ],

        "x": np.round(x, 5).tolist(),
        "y": np.round(y, 5).tolist(),
        "z": np.round(z_centres_mm, 5).tolist(),

        "temperature_volume": rounded_volume.tolist(),

        # The mid-plane map is through the middle of the silicon die.
        "temperature_map": rounded_volume[
            DIE_LAYERS // 2
        ].tolist(),

        # The top of the complete model is the cooler's top surface.
        "top_surface_map": rounded_volume[-1].tolist(),

        # The bottom is the bottom surface of the silicon die.
        "bottom_surface_map": rounded_volume[0].tolist(),

        "depth_profile": rounded_volume[:, iy, ix].tolist(),

        "hottest_location": {
            "x": round(float(x[ix]), 3),
            "y": round(float(y[iy]), 3),
            "z": round(float(z_centres_mm[iz]), 3)
        },

        "hotspots": clean_hotspots,
        "hotspot_power": round(hotspot_power, 3),
        "background_power": round(background_power, 3),
        "total_power": total_power,

        "package_layers": [
            "Silicon die",
            "Thermal interface material",
            "Copper heat spreader",
            "Aluminium cooler base"
        ],

        "model_notes": [
            "3D transient conduction is calculated through the silicon die, TIM, heat spreader and cooler base.",
            "Heat generation is applied inside the silicon die only.",
            "Thermal contact resistance is included at material interfaces.",
            "The cooler is represented by an effective thermal resistance to ambient.",
            "Package dimensions and material properties are illustrative assumptions.",
            "The model does not include detailed fin geometry, coolant flow, temperature-dependent properties or a validated failure mechanism.",
            "Threshold crossing is a simulated temperature event, not a prediction of actual chip death or lifetime."
        ]
    }


def aging_factor(temp_c, reference_c=70.0, activation_ev=0.7):
    """
    Relative electromigration ageing from the temperature term of
    Black's equation, assuming the same current density.
    Ea = 0.7 eV and the 70 C reference are assumptions.
    """
    boltzmann_ev = 8.617333e-5
    return math.exp(
        activation_ev / boltzmann_ev
        * (1.0 / (reference_c + 273.15) - 1.0 / (temp_c + 273.15))
    )


def build_solutions(data, result):
    """Suggest fixes when the die reaches the temperature threshold."""
    if result["crossing_time"] is None:
        return []

    ambient = float(data.get("ambient", 25.0))
    limit = result["threshold"]
    rise = result["max_temperature"] - ambient
    power = result["total_power"]
    tips = []

    # The model is linear: temperature rise is proportional to power
    # (with every hotspot scaled by the same factor).
    safe_power = math.floor(power * (limit - ambient) / rise)
    if safe_power < power:
        cut = 100.0 * (1.0 - safe_power / power)
        tips.append(
            f"Limit power to about {safe_power} W (reduce by {cut:.0f}%), "
            "for example with lower clock speed and voltage. Lower each hotspot by the same percentage."
        )

    # Re-run the simulation with each stronger cooler.
    current = COOLER_RESISTANCE[result["cooling_mode"]]
    for mode, resistance in COOLER_RESISTANCE.items():
        if resistance < current:
            trial = simulate_3d({**data, "cooling_mode": mode})
            verdict = (
                "stays below the limit"
                if trial["crossing_time"] is None
                else "still crosses the limit"
            )
            tips.append(
                f"Switch to {mode} cooling: peak "
                f"{trial['max_temperature']:.0f} C, {verdict}."
            )

    max_ambient = math.floor(limit - rise)
    if max_ambient >= 10:
        tips.append(f"Keep the surrounding air at {max_ambient} C or below.")

    if result["crossing_time"] >= 1:
        tips.append(
            "Run this load for less than "
            f"{result['crossing_time']:.0f} seconds at a time."
        )

    return tips


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/chips")
def get_chips():
    return jsonify(CHIP_DATABASE)


@app.route("/simulate", methods=["POST"])
def run_simulation():
    try:
        data = request.get_json(force=True)
        result = simulate_3d(data)
        result["solutions"] = build_solutions(data, result)
        result["aging_factor"] = round(
            aging_factor(result["final_max_temperature"]), 2
        )
        return jsonify(result)

    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        app.logger.exception("Thermal simulation failed")
        return jsonify({
            "error": "Simulation failed. Check the Flask terminal for details."
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )