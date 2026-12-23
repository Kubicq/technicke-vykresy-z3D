"""Testovací díly se známými rozměry (STEP i STL)."""
from pathlib import Path
from build123d import *

def parts():
    with BuildPart() as deska:
        Box(80, 50, 8, align=(Align.CENTER, Align.CENTER, Align.MIN))
        fillet(deska.edges().filter_by(Axis.Z), 6)
        with Locations((0, 0, 8)):
            with GridLocations(60, 30, 2, 2):
                CounterBoreHole(1.7, 3.1, 3.2)
        with BuildSketch(Plane.XY):
            SlotOverall(24, 8)
        extrude(amount=8, mode=Mode.SUBTRACT)
    with BuildPart() as priruba:
        Cylinder(30, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(15, 25, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Hole(8)
        with Locations((0, 0, 6)):
            with PolarLocations(22.5, 6):
                CounterSinkHole(2.2, 4.4)
    return {"deska": deska.part, "priruba": priruba.part}

if __name__ == "__main__":
    d = Path(__file__).parent / "modely"; d.mkdir(exist_ok=True)
    for n, p in parts().items():
        export_step(p, str(d / f"{n}.step"))
        export_stl(p, str(d / f"{n}.stl"), tolerance=.01, angular_tolerance=.1)
