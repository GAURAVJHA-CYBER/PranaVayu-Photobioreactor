"""
PranaVayu — Simulation & Data Analysis
=======================================
Frugal-innovation air quality system for high-density transit hubs
(metro stations / bus stops) using microalgae-based CO2 sequestration.

This script SIMULATES realistic sensor data for a busy underground metro
platform over one week (hourly resolution), models the effect of the
PranaVayu algae-panel array on CO2 / PM2.5 / O2, and produces:
  1. A cleaned dataset (CSV)
  2. Summary statistics (CSV)
  3. Six analysis charts (PNG) used in the report / presentation

NOTE ON ASSUMPTIONS (all clearly flagged so you can defend them in a viva):
  - Baseline CO2/PM2.5 curves follow published patterns for Indian
    underground metro platforms (peak-hour crowding raises CO2 well above
    outdoor ambient, PM2.5 stays elevated due to poor ventilation + dust
    resuspension). Exact numbers here are SIMULATED, not measured.
  - Algae CO2 fixation uses the standard photosynthesis stoichiometry:
    ~1.88 kg CO2 fixed per kg of dry algal biomass produced
    (6 CO2 + 6 H2O -> C6H12O6 + 6 O2, scaled to algal biomass composition).
  - Biomass productivity for a low-cost open panel-PBR (photobioreactor)
    is assumed at 12-18 g/m2/day (frugal, non-optimized system — much
    lower than lab-scale closed PBRs which reach 40-60 g/m2/day).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ----------------------------------------------------------------------
# 0. SETUP
# ----------------------------------------------------------------------
np.random.seed(42)
BASE = Path(__file__).parent
CHARTS = BASE / "charts"
DATA = BASE / "data"
CHARTS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_BEFORE = "#8c8c8c"
COLOR_AFTER = "#1a8a5f"
COLOR_ACCENT = "#e0722b"

# ----------------------------------------------------------------------
# 1. SIMULATE ONE WEEK OF HOURLY DATA AT A METRO PLATFORM (CHOKE POINT)
# ----------------------------------------------------------------------
hours = pd.date_range("2026-06-01 00:00", periods=24 * 7, freq="h")
df = pd.DataFrame({"timestamp": hours})
df["hour"] = df.timestamp.dt.hour
df["day"] = df.timestamp.dt.day_name()

# --- Footfall model: two rush-hour peaks (9AM & 6PM), low at night -----
def footfall_curve(h):
    morning = 900 * np.exp(-((h - 9) ** 2) / (2 * 1.6 ** 2))
    evening = 1000 * np.exp(-((h - 18.5) ** 2) / (2 * 1.8 ** 2))
    base = 80
    return base + morning + evening

df["footfall_per_hr"] = df.hour.apply(footfall_curve) * np.random.uniform(0.9, 1.1, len(df))
df["footfall_per_hr"] = df["footfall_per_hr"].round().astype(int)

# --- Baseline (BEFORE PranaVayu) pollutant levels -----------------------
# CO2: outdoor ambient ~420ppm; underground + crowding pushes it up sharply
df["co2_before_ppm"] = (
    430
    + 0.55 * df["footfall_per_hr"]
    + np.random.normal(0, 25, len(df))
).clip(lower=420)

# PM2.5: poor ventilation + dust resuspension from train movement/footfall
df["pm25_before"] = (
    55
    + 0.045 * df["footfall_per_hr"]
    + 12 * np.sin(df.hour / 24 * 2 * np.pi + 1)
    + np.random.normal(0, 6, len(df))
).clip(lower=30)

# O2: stays close to 20.9% but dips marginally in poorly ventilated, crowded spells
df["o2_before_pct"] = (
    20.9 - 0.00035 * df["footfall_per_hr"] + np.random.normal(0, 0.02, len(df))
).clip(upper=20.9)

# --- PranaVayu effect model ---------------------------------------------
# Algae panels run continuously; efficiency is light-dependent (uses metro's
# platform lighting / skylights where available) and saturates at high CO2
# (more substrate => more fixation, up to the panel's max uptake capacity).
LIGHT_FACTOR = 0.6 + 0.4 * np.sin((df.hour - 6) / 24 * 2 * np.pi).clip(lower=0)  # rough diurnal proxy for station lighting/skylight use
co2_excess = (df["co2_before_ppm"] - 420).clip(lower=0)
max_uptake_ppm = 160  # cap: panel array can pull down at most this many ppm/hr equivalent
co2_reduction = (max_uptake_ppm * (co2_excess / (co2_excess + 250))) * LIGHT_FACTOR

df["co2_after_ppm"] = (df["co2_before_ppm"] - co2_reduction).clip(lower=418)

# PM2.5 reduction: algae panel housing doubles as a bio-filter stage (mesh + biofilm)
pm25_reduction_pct = 0.22 * LIGHT_FACTOR + 0.05
df["pm25_after"] = df["pm25_before"] * (1 - pm25_reduction_pct)

# O2 release: photosynthesis releases O2 roughly proportional to CO2 fixed
df["o2_after_pct"] = df["o2_before_pct"] + (co2_reduction / 10000) * 32 / 44 * 1e2 / 100
# (stoichiometric O2:CO2 molar ~1:1; scaled down — effect is small & localized, as expected)

# --- Algae biomass growth & CO2 fixed (system performance) --------------
PANEL_AREA_M2 = 6          # frugal footprint: fits a station pillar/kiosk
PRODUCTIVITY_G_M2_DAY = 15  # g dry biomass / m2 / day (low-cost open panel-PBR)
CO2_FIXED_PER_KG_BIOMASS = 1.88  # kg CO2 per kg biomass (photosynthesis stoichiometry)

df["date"] = df.timestamp.dt.date
daily = df.groupby("date").agg(
    footfall=("footfall_per_hr", "sum"),
    co2_before_avg=("co2_before_ppm", "mean"),
    co2_after_avg=("co2_after_ppm", "mean"),
    pm25_before_avg=("pm25_before", "mean"),
    pm25_after_avg=("pm25_after", "mean"),
).reset_index()

daily["biomass_g"] = PANEL_AREA_M2 * PRODUCTIVITY_G_M2_DAY
daily["co2_fixed_kg"] = daily["biomass_g"] / 1000 * CO2_FIXED_PER_KG_BIOMASS
daily["o2_released_kg"] = daily["co2_fixed_kg"] * (32 / 44)  # stoichiometric mass ratio

# ----------------------------------------------------------------------
# 2. SAVE CLEANED DATASETS
# ----------------------------------------------------------------------
df.to_csv(DATA / "pranavayu_hourly_data.csv", index=False)
daily.to_csv(DATA / "pranavayu_daily_summary.csv", index=False)

summary = pd.DataFrame({
    "metric": [
        "Avg CO2 before (ppm)", "Avg CO2 after (ppm)", "CO2 reduction (%)",
        "Avg PM2.5 before (ug/m3)", "Avg PM2.5 after (ug/m3)", "PM2.5 reduction (%)",
        "Peak-hour CO2 before (ppm)", "Peak-hour CO2 after (ppm)",
        "Total CO2 fixed in 7 days (kg)", "Total O2 released in 7 days (kg)",
        "Avg daily footfall",
    ],
    "value": [
        round(df.co2_before_ppm.mean(), 1),
        round(df.co2_after_ppm.mean(), 1),
        round((1 - df.co2_after_ppm.mean() / df.co2_before_ppm.mean()) * 100, 1),
        round(df.pm25_before.mean(), 1),
        round(df.pm25_after.mean(), 1),
        round((1 - df.pm25_after.mean() / df.pm25_before.mean()) * 100, 1),
        round(df.loc[df.footfall_per_hr > df.footfall_per_hr.quantile(0.85), "co2_before_ppm"].mean(), 1),
        round(df.loc[df.footfall_per_hr > df.footfall_per_hr.quantile(0.85), "co2_after_ppm"].mean(), 1),
        round(daily.co2_fixed_kg.sum(), 2),
        round(daily.o2_released_kg.sum(), 2),
        int(daily.footfall.mean()),
    ],
})
summary.to_csv(DATA / "pranavayu_summary_stats.csv", index=False)
print(summary.to_string(index=False))

# ----------------------------------------------------------------------
# 3. CHARTS
# ----------------------------------------------------------------------

# Chart 1 — CO2 levels over the week, before vs after
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(df.timestamp, df.co2_before_ppm, color=COLOR_BEFORE, lw=1.3, label="Before PranaVayu")
ax.plot(df.timestamp, df.co2_after_ppm, color=COLOR_AFTER, lw=1.5, label="After PranaVayu")
ax.axhline(1000, color=COLOR_ACCENT, ls="--", lw=1, label="Discomfort threshold (1000 ppm)")
ax.set_ylabel("CO2 (ppm)")
ax.set_title("Platform CO2 Levels — One Week, Hourly", fontsize=12, fontweight="bold")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(CHARTS / "01_co2_timeseries.png")
plt.close(fig)

# Chart 2 — PM2.5 before vs after
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(df.timestamp, df.pm25_before, color=COLOR_BEFORE, lw=1.3, label="Before PranaVayu")
ax.plot(df.timestamp, df.pm25_after, color=COLOR_AFTER, lw=1.5, label="After PranaVayu")
ax.axhline(60, color=COLOR_ACCENT, ls="--", lw=1, label="CPCB 24h PM2.5 limit (60 ug/m3)")
ax.set_ylabel("PM2.5 (ug/m3)")
ax.set_title("Platform PM2.5 Levels — One Week, Hourly", fontsize=12, fontweight="bold")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(CHARTS / "02_pm25_timeseries.png")
plt.close(fig)

# Chart 3 — Footfall vs CO2 correlation (choke-point effect)
fig, ax = plt.subplots(figsize=(6.5, 5))
sc = ax.scatter(df.footfall_per_hr, df.co2_before_ppm, s=14, alpha=0.55,
                 c=COLOR_BEFORE, label="Before PranaVayu")
sc2 = ax.scatter(df.footfall_per_hr, df.co2_after_ppm, s=14, alpha=0.55,
                  c=COLOR_AFTER, label="After PranaVayu")
z1 = np.polyfit(df.footfall_per_hr, df.co2_before_ppm, 1)
z2 = np.polyfit(df.footfall_per_hr, df.co2_after_ppm, 1)
xs = np.linspace(df.footfall_per_hr.min(), df.footfall_per_hr.max(), 50)
ax.plot(xs, np.polyval(z1, xs), color=COLOR_BEFORE, lw=2)
ax.plot(xs, np.polyval(z2, xs), color=COLOR_AFTER, lw=2)
ax.set_xlabel("Footfall (people/hour)")
ax.set_ylabel("CO2 (ppm)")
ax.set_title("Crowd Density vs CO2 — the 'Choke Point' Effect", fontsize=12, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(CHARTS / "03_footfall_vs_co2.png")
plt.close(fig)

# Chart 4 — Average reduction bar chart
fig, ax = plt.subplots(figsize=(6, 4.5))
labels = ["CO2\n(avg ppm)", "PM2.5\n(avg ug/m3)"]
before_vals = [df.co2_before_ppm.mean(), df.pm25_before.mean()]
after_vals = [df.co2_after_ppm.mean(), df.pm25_after.mean()]
x = np.arange(len(labels))
w = 0.32
b1 = ax.bar(x - w/2, before_vals, w, label="Before", color=COLOR_BEFORE)
b2 = ax.bar(x + w/2, after_vals, w, label="After", color=COLOR_AFTER)
ax.bar_label(b1, fmt="%.0f", fontsize=8)
ax.bar_label(b2, fmt="%.0f", fontsize=8)
ax.set_xticks(x, labels)
ax.set_title("Average Pollutant Levels: Before vs After", fontsize=12, fontweight="bold")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(CHARTS / "04_before_after_bar.png")
plt.close(fig)

# Chart 5 — Daily CO2 fixed & O2 released by the algae panel array
fig, ax1 = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(daily))
ax1.bar(x - 0.18, daily.co2_fixed_kg, width=0.35, color=COLOR_AFTER, label="CO2 fixed (kg/day)")
ax1.bar(x + 0.18, daily.o2_released_kg, width=0.35, color=COLOR_ACCENT, label="O2 released (kg/day)")
ax1.set_xticks(x, [d.strftime("%a") for d in pd.to_datetime(daily.date)])
ax1.set_ylabel("kg / day")
ax1.set_title(f"Algae Panel Output — {PANEL_AREA_M2} m2 array, "
              f"{PRODUCTIVITY_G_M2_DAY} g/m2/day productivity", fontsize=11, fontweight="bold")
ax1.legend(frameon=False)
fig.tight_layout()
fig.savefig(CHARTS / "05_biomass_co2_o2.png")
plt.close(fig)

# Chart 6 — 24-hr average profile (diurnal pattern), before vs after
hourly_avg = df.groupby("hour")[["co2_before_ppm", "co2_after_ppm", "footfall_per_hr"]].mean()
fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
ax1.plot(hourly_avg.index, hourly_avg.co2_before_ppm, color=COLOR_BEFORE, lw=2, label="CO2 before")
ax1.plot(hourly_avg.index, hourly_avg.co2_after_ppm, color=COLOR_AFTER, lw=2, label="CO2 after")
ax1.set_xlabel("Hour of day")
ax1.set_ylabel("CO2 (ppm)")
ax2 = ax1.twinx()
ax2.fill_between(hourly_avg.index, hourly_avg.footfall_per_hr, color=COLOR_ACCENT, alpha=0.15, label="Footfall")
ax2.set_ylabel("Footfall (people/hr)", color=COLOR_ACCENT)
ax1.set_title("24-Hour Average Profile: CO2 vs Commuter Footfall", fontsize=12, fontweight="bold")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(CHARTS / "06_diurnal_profile.png")
plt.close(fig)

print("\nAll charts saved to:", CHARTS)
print("All data files saved to:", DATA)
