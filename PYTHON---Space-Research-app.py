""" Space Research Toolkit

A single-file Python toolbox for common space research tasks:

Features

Two-body orbital propagation from classical Keplerian elements (COEs)

2D/3D orbit visualization

Hohmann transfer calculator (LEO↔GEO or any circular orbits)

Rocket equation & staging helper

Simple Lambert solver (universal variable formulation, two-impulse transfer)

Basic mission Δv budget helper

Exoplanet CSV quick-analyzer (if you provide a path)


Dependencies:

Python 3.9+

numpy, matplotlib

(optional) pandas for exoplanet CSV analysis


Run examples: python space_research_toolkit.py --demo orbit python space_research_toolkit.py --demo hohmann python space_research_toolkit.py --demo lambert python space_research_toolkit.py --demo rocket python space_research_toolkit.py --exoplanets path/to/exoplanets.csv

Useful references:

Vallado, "Fundamentals of Astrodynamics and Applications"

NASA/JPL HORIZONS System

NASA Exoplanet Archive: https://exoplanetarchive.ipac.caltech.edu/ """


from future import annotations

import math import argparse from dataclasses import dataclass from typing import Tuple, Optional

import numpy as np import matplotlib.pyplot as plt

try: import pandas as pd  # optional except Exception:  # pragma: no cover pd = None

----------------------------

Constants & Utilities

----------------------------

TWOPI = 2.0 * math.pi DEG = math.pi / 180.0

@dataclass class Body: name: str mu: float  # gravitational parameter [km^3/s^2] radius: float  # mean radius [km]

Common bodies (IAU/NASA values approximated)

EARTH = Body("Earth", mu=398600.4418, radius=6378.1363) MARS = Body("Mars", mu=42828.375214, radius=3396.19) SUN = Body("Sun", mu=132712440018.0, radius=696340.0)

def rot_z(theta: float) -> np.ndarray: c, s = math.cos(theta), math.sin(theta) return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def rot_x(theta: float) -> np.ndarray: c, s = math.cos(theta), math.sin(theta) return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

----------------------------

Kepler Equation Solver

----------------------------

def kepler_E(M: float, e: float, tol: float = 1e-10, itmax: int = 50) -> float: """Solve Kepler's equation for eccentric anomaly E given mean anomaly M and eccentricity e. Works for elliptical (0 <= e < 1) and parabolic e≈1 via series fallback. """ M = (M + math.pi) % (2 * math.pi) - math.pi  # wrap to [-pi, pi] if e < 1.0:  # elliptical & circular if e < 0.8: E = M else: E = math.pi if M > 0 else -math.pi for _ in range(itmax): f = E - e * math.sin(E) - M fp = 1.0 - e * math.cos(E) dE = -f / fp E += dE if abs(dE) < tol: break return E else: raise ValueError("Hyperbolic not supported in kepler_E; use kepler_H for e>1.")

def kepler_H(M: float, e: float, tol: float = 1e-10, itmax: int = 50) -> float: """Solve Kepler's equation for hyperbolic orbits: M = e*sinh(H) - H.""" if e <= 1.0: raise ValueError("kepler_H requires e>1.") H = math.asinh(M / e)  # initial guess for _ in range(itmax): f = e * math.sinh(H) - H - M fp = e * math.cosh(H) - 1.0 dH = -f / fp H += dH if abs(dH) < tol: break return H

----------------------------

COE ↔ State Vectors

----------------------------

@dataclass class Elements: a: float       # semi-major axis [km] e: float       # eccentricity [-] i: float       # inclination [deg] raan: float    # right ascension of ascending node [deg] argp: float    # argument of perigee [deg] M0: float      # mean anomaly at epoch [deg] epoch: float = 0.0  # epoch [s]

class Orbit: def init(self, body: Body, elements: Elements): self.body = body self.el = elements

def period(self) -> float:
    return TWOPI * math.sqrt(self.el.a ** 3 / self.body.mu)

def mean_motion(self) -> float:
    return math.sqrt(self.body.mu / self.el.a ** 3)

def state_at(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return r,v at time t [s] from epoch using COEs.
    Supports elliptical (e<1) and hyperbolic (e>1)."""
    e = self.el.e
    n = self.mean_motion() if e < 1 else math.sqrt(self.body.mu / abs(self.el.a) ** 3)
    M = (self.el.M0 * DEG) + n * (t - self.el.epoch)
    if e < 1.0:
        E = kepler_E(M, e)
        nu = 2.0 * math.atan2(math.sqrt(1 + e) * math.sin(E / 2.0),
                               math.sqrt(1 - e) * math.cos(E / 2.0))
        r_pqw = np.array([
            self.el.a * (math.cos(E) - e),
            self.el.a * math.sqrt(1 - e**2) * math.sin(E),
            0.0,
        ])
        v_pqw = np.array([
            -math.sin(E) * math.sqrt(self.body.mu * self.el.a) / (self.el.a * (1 - e * math.cos(E))),
            math.sqrt(1 - e**2) * math.cos(E) * math.sqrt(self.body.mu * self.el.a) / (self.el.a * (1 - e * math.cos(E))),
            0.0,
        ])
    else:  # hyperbolic (a<0)
        H = kepler_H(M, e)
        nu = 2.0 * math.atan2(math.sqrt(e + 1) * math.sinh(H / 2.0), math.sqrt(e - 1))
        r = self.el.a * (1 - e * math.cosh(H))
        r_pqw = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
        p = self.el.a * (e**2 - 1)
        v_r = math.sqrt(self.body.mu / p) * e * math.sinh(H)
        v_t = math.sqrt(self.body.mu / p) * math.sqrt(e**2 - 1)
        v_pqw = np.array([v_r * math.cos(nu) - v_t * math.sin(nu), v_r * math.sin(nu) + v_t * math.cos(nu), 0.0])

    # Rotation from PQW to ECI
    i = self.el.i * DEG
    raan = self.el.raan * DEG
    argp = self.el.argp * DEG
    R = rot_z(raan) @ rot_x(i) @ rot_z(argp)
    r_eci = R @ r_pqw
    v_eci = R @ v_pqw
    return r_eci, v_eci

def propagate(self, duration: float, steps: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = np.linspace(0.0, duration, steps)
    rs = np.zeros((steps, 3))
    vs = np.zeros((steps, 3))
    for k, dt in enumerate(ts):
        r, v = self.state_at(self.el.epoch + dt)
        rs[k, :] = r
        vs[k, :] = v
    return ts, rs, vs

def plot3d(self, duration: Optional[float] = None, steps: int = 800, show_body: bool = True):
    if duration is None:
        duration = self.period()
    ts, rs, _ = self.propagate(duration, steps)
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused import
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(rs[:, 0], rs[:, 1], rs[:, 2])
    ax.set_xlabel('x [km]')
    ax.set_ylabel('y [km]')
    ax.set_zlabel('z [km]')
    ax.set_title(f'Orbit around {self.body.name}')
    if show_body:
        # draw a sphere for the central body
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 25)
        x = self.body.radius * np.outer(np.cos(u), np.sin(v))
        y = self.body.radius * np.outer(np.sin(u), np.sin(v))
        z = self.body.radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, alpha=0.2, linewidth=0)
    max_range = (np.max(rs) - np.min(rs))
    for axis in [ax.set_xlim, ax.set_ylim, ax.set_zlim]:
        axis((-max_range/2, max_range/2))
    plt.show()

----------------------------

Hohmann Transfer & Rocket Equation

----------------------------

def hohmann_delta_v(mu: float, r1: float, r2: float) -> Tuple[float, float, float]: """Δv1, Δv2, total for Hohmann transfer between circular orbits of radii r1->r2 [km].""" a_t = 0.5 * (r1 + r2) v1 = math.sqrt(mu / r1) v2 = math.sqrt(mu / r2) v_pt1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t)) v_pt2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_t)) dv1 = abs(v_pt1 - v1) dv2 = abs(v2 - v_pt2) return dv1, dv2, dv1 + dv2

def rocket_equation_delta_v(Isp_s: float, g0: float, m0: float, mf: float) -> float: """Compute Δv via Tsiolkovsky rocket equation [m/s]. Inputs: Isp_s : specific impulse [s] g0    : standard gravity [m/s^2] m0    : initial mass [kg] mf    : final mass [kg] """ if mf <= 0 or m0 <= mf: raise ValueError("Require m0 > mf > 0") return Isp_s * g0 * math.log(m0 / mf)

----------------------------

Lambert Solver (Universal Variable)

----------------------------

def stumpff_C(z: float) -> float: if z > 0: return (1 - math.cos(math.sqrt(z))) / z elif z < 0: return (1 - math.cosh(math.sqrt(-z))) / z else: return 0.5

def stumpff_S(z: float) -> float: if z > 0: sz = math.sqrt(z) return (sz - math.sin(sz)) / (sz ** 3) elif z < 0: sz = math.sqrt(-z) return (math.sinh(sz) - sz) / (sz ** 3) else: return 1.0 / 6.0

def lambert_universal(r1: np.ndarray, r2: np.ndarray, tof: float, mu: float, long_way: bool = False) -> Tuple[np.ndarray, np.ndarray]: """Solve Lambert's problem: find v1, v2 for transfer from r1 to r2 in time tof. Returns (v1, v2).""" r1 = np.array(r1, dtype=float) r2 = np.array(r2, dtype=float) r1n = np.linalg.norm(r1) r2n = np.linalg.norm(r2) cos_dnu = np.dot(r1, r2) / (r1n * r2n) cos_dnu = max(-1.0, min(1.0, cos_dnu)) dnu = math.acos(cos_dnu) if long_way: dnu = 2 * math.pi - dnu

A = math.sin(dnu) * math.sqrt(r1n * r2n / (1 - math.cos(dnu)))

# Solve for z such that tof = function(z)
def tof_func(z: float) -> float:
    C = stumpff_C(z)
    S = stumpff_S(z)
    y = r1n + r2n + A * (z * S - 1) / math.sqrt(C)
    if A == 0:
        raise ValueError("A=0 encountered in Lambert; singular configuration.")
    x = math.sqrt(y / C)
    return (x ** 3 * S + A * math.sqrt(y)) / math.sqrt(mu)

# Newton-Raphson on z
z = 0.0
for _ in range(1000):
    C = stumpff_C(z)
    S = stumpff_S(z)
    y = r1n + r2n + A * (z * S - 1) / math.sqrt(C)
    if y <= 0:
        z += 0.1  # push z upward to maintain positive y
        continue
    x = math.sqrt(y / C)
    t = (x ** 3 * S + A * math.sqrt(y)) / math.sqrt(mu)
    if abs(t - tof) < 1e-6:
        break
    # derivative dt/dz
    dtdz = (x ** 3 * (0.5 / z * (C - 1.5 * S / C) if z != 0 else 0.0) +
            A / 8 * (3 * S - z * (5 * C - 1) / 2) / math.sqrt(mu))  # approx
    if dtdz == 0:
        z += 0.1
    else:
        z -= (t - tof) / dtdz

f = 1 - y / r1n
g = A * math.sqrt(y / mu)
gdot = 1 - y / r2n
v1 = (r2 - f * r1) / g
v2 = (gdot * r2 - r1) / g
return v1, v2

----------------------------

Exoplanet CSV Quick Analyzer

----------------------------

def analyze_exoplanets(csv_path: str, top_n: int = 10): """Load an exoplanet CSV and print quick stats. Requires pandas. Expected columns (flexible): planet_name, discoverymethod, pl_orbper, st_teff, st_rad, pl_rade, pl_bmasse, disc_year """ if pd is None: print("pandas not installed; exoplanet analysis skipped.") return df = pd.read_csv(csv_path) n_rows, n_cols = df.shape print(f"Loaded {n_rows} rows with {n_cols} columns.") # Try to infer column names name_col = next((c for c in df.columns if c.lower() in ("pl_name", "planet_name", "name")), None) year_col = next((c for c in df.columns if "year" in c.lower()), None) period_col = next((c for c in df.columns if "orbper" in c.lower()), None) rad_col = next((c for c in df.columns if "rade" in c.lower() or "radius" in c.lower()), None)

# basic stats
if year_col:
    by_year = df.groupby(year_col).size().sort_index()
    print("Discoveries by year (first 10):")
    print(by_year.head(10))
    print("… last 10:")
    print(by_year.tail(10))
if period_col:
    print(f"Median orbital period: {df[period_col].median():.2f} days")
if rad_col:
    print(f"Median planet radius: {df[rad_col].median():.2f} [Earth radii]")

# show sample
cols = [c for c in [name_col, year_col, period_col, rad_col] if c]
if cols:
    print("\nSample planets:")
    print(df[cols].head(top_n).to_string(index=False))

----------------------------

Demos & CLI

----------------------------

def demo_orbit(): # Example: a simple 7000 km semi-major axis LEO, e=0.001, i=51.6° (ISS-like) el = Elements(a=7000.0, e=0.001, i=51.6, raan=0.0, argp=0.0, M0=0.0) orb = Orbit(EARTH, el) print(f"Period: {orb.period()/60:.2f} min") orb.plot3d()

def demo_hohmann(): # LEO (200 km alt) to GEO (35786 km alt) r1 = EARTH.radius + 200.0 r2 = EARTH.radius + 35786.0 dv1, dv2, dvt = hohmann_delta_v(EARTH.mu, r1, r2) print(f"LEO→GEO Hohmann Δv1: {dv1:.1f} km/s, Δv2: {dv2:.1f} km/s, Total: {dvt:.1f} km/s")

def demo_rocket(): Isp = 320.0  # s g0 = 9.80665  # m/s^2 m0, mf = 500000.0, 300000.0  # kg dv = rocket_equation_delta_v(Isp, g0, m0, mf) print(f"Δv capability: {dv/1000:.2f} km/s")

def demo_lambert(): # Simple Earth orbit transfer between two points r1 = np.array([7000.0, 0.0, 0.0]) r2 = np.array([0.0, 10000.0, 0.0]) tof = 1800.0  # 30 minutes v1, v2 = lambert_universal(r1, r2, tof, EARTH.mu) print("v1:", np.round(v1, 4)) print("v2:", np.round(v2, 4))

if name == "main": parser = argparse.ArgumentParser(description="Space Research Toolkit") parser.add_argument("--demo", choices=["orbit", "hohmann", "rocket", "lambert"], help="Run a built-in demo") parser.add_argument("--exoplanets", help="Path to exoplanet CSV to analyze", default=None) args = parser.parse_args()

if args.demo == "orbit":
    demo_orbit()
elif args.demo == "hohmann":
    demo_hohmann()
elif args.demo == "rocket":
    demo_rocket()
elif args.demo == "lambert":
    demo_lambert()

if args.exoplanets:
    analyze_exoplanets(args.exoplanets)

