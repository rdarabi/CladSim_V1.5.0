; CladSim example 2: axial cladding tracks on a 316L shaft (use with shaft_D30_L60.stl)
; shaft axis = X, top generatrix at Z=0; Z = top of the layer being deposited
G21 G90
G0 X8 Y-1.5 Z0.60
M3 S1000
G1 X52 F720
M5
G0 X52 Y0.0 Z0.60
M3 S1000
G1 X8 F720
M5
G0 X8 Y1.5 Z0.60
M3 S1000
G1 X52 F720
M5
G4 P2000
G0 X8 Y-1.5 Z1.20
M3 S1000
G1 X52 F720
M5
G0 X52 Y0.0 Z1.20
M3 S1000
G1 X8 F720
M5
G0 X8 Y1.5 Z1.20
M3 S1000
G1 X52 F720
M5
G4 P2000
M30
