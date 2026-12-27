import time


def solve_static(mapdl):
    start_time = time.perf_counter()

    mapdl.slashsolu()
    mapdl.nlgeom("OFF")
    mapdl.antype("STATIC")
    mapdl.solve()
    mapdl.finish()

    return time.perf_counter() - start_time
