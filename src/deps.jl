#! /bin/env julial

import Pkg

Pkg.activate(".")
Pkg.add("Accessors")
Pkg.add("CSV")
Pkg.add("DataFrames")
Pkg.add("DataStructures")
Pkg.add("Distances")
Pkg.add("Format")
Pkg.add("Graphs")
Pkg.add("JSON")
Pkg.add("Plots")
Pkg.add("Revise")
Pkg.add("TimerOutputs")
Pkg.update()
