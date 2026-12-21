#more updates coming soon...
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def run_mumax3(script, name, verbose=False):
    from subprocess import run, PIPE, STDOUT
    from os import path

    scriptfile = name + ".txt"
    outputdir = name + ".out"

    with open(scriptfile, "w") as f:
        f.write(script)

    # call mumax3 to execute this script
    p = run(["mumax3", "-f", scriptfile], stdout=PIPE, stderr=STDOUT)
    if verbose or p.returncode != 0:
        print(p.stdout.decode('UTF-8'))

    if path.exists(outputdir + "/table.txt"):
        table_pandas = read_mumax3_table(outputdir + "/table.txt")
        table_text = read_mumax3_table_text(outputdir + "./table.txt")

    else:
        table_pandas = None
        table_text = None

    #fields = read_mumax3_ovffiles(outputdir)

    return table_pandas, table_text  #, fields


def read_mumax3_table_text(filename):
    table_file = open(filename, "r")
    tabletext = table_file.read()
    return tabletext


def read_mumax3_table(filename):
    """Puts the mumax3 output table in a pandas dataframe"""

    from pandas import read_table

    table = read_table(filename)
    table.columns = ' '.join(table.columns).split()[1::2]

    return table


def getphases_columns(table, t_start, t_end, sensor_columns, frequency):
    t = table["t"].to_numpy()
    mask = (t >= t_start) & (t <= t_end)
    t = t[mask]
    omega = 2 * np.pi * frequency
    tau = t - t[0]
    matrix = np.column_stack([
        np.cos(omega * tau),
        np.sin(omega * tau),
        np.ones_like(tau)
    ])
    phases = []
    for column in sensor_columns:
        signal = table[column].to_numpy()[mask]
        a, b, c = np.linalg.lstsq(matrix, signal, rcond=None)[0]
        phases.append(np.arctan2(-b, a))
    return phases


def getphase1(table, t_start, t_end, sensor_column, frequency):
    t = table["t"].to_numpy()
    mask = (t >= t_start) & (t <= t_end)
    t = t[mask]
    omega = 2 * np.pi * frequency
    tau = t - t[0]
    matrix = np.column_stack([
        np.cos(omega * tau),
        np.sin(omega * tau),
        np.ones_like(tau)
    ])
    signal = table[sensor_column].to_numpy()[mask]
    a, b, c = np.linalg.lstsq(matrix, signal, rcond=None)[0]
    return np.arctan2(-b, a)


def get_wavelength(table, frequency, sensor_positions, sensor_columns, t_start, t_end):
    phases = np.array(getphases_columns(table, t_start, t_end, sensor_columns, frequency))
    x = np.array(sensor_positions)
    order = np.argsort(x)
    x = x[order]
    phases = phases[order]
    phases = np.unwrap(phases)
    k_values = - np.diff(phases) / np.diff(x)
    k = np.average(k_values, weights=np.diff(x))
    wavelength = 2 * np.pi / abs(k)
    return wavelength


def getwavelength(frequency, eta, sensor_positions, width, cellsize, t_start, t_end):
    table_pandas = run_mumax3_getwavelength(frequency, eta, sensor_positions, width, cellsize)
    wav = get_wavelength(table_pandas, frequency, sensor_positions, ["mxS1", "mxS2", "mxS3"], t_start, t_end)
    return wav


def run_mumax3_getwavelength(frequency, eta, sensor_positions, width, cellsize):
    sensor_1 = sensor_positions[0]
    sensor_2 = sensor_positions[1]
    sensor_3 = sensor_positions[2]
    script = f"""
frequency := {frequency}
width := {width}
B0 := 4e-3
Msat = 1.1e6
Aex = 18.5e-12
alpha = 0.004
Ku1 = 8.3e5
AnisU = vector(0, 0, 1)
eta := {eta}
etaamp := 1/(sqrt(1+eta*eta))
alpha_0 := 0.004
alpha_max := 0.75
delta_alpha := alpha_max - alpha_0

cellsizex := {cellsize}
cellsizey := {cellsize}
absorber_width := 120e-9 / 4
sensor_width := 5e-9
generator_w := 30e-9
length := 512 * cellsizex / 2
setgridsize(512, floor(width/cellsizey), 1)
setcellsize({cellsize}, {cellsize}, 1e-9)

AbsorberL1 := rect(absorber_width, width).transl(length - 3.5 * absorber_width,0,0)
AbsorberL2 := rect(absorber_width, width).transl(length - 2.5 * absorber_width,0,0)
AbsorberL3 := rect(absorber_width, width).transl(length - 1.5 * absorber_width,0,0)
AbsorberL4 := rect(absorber_width, width).transl(length - 0.5 * absorber_width,0,0)
AbsorberL := AbsorberL1.Add(AbsorberL2).Add(AbsorberL3).Add(AbsorberL4)

AbsorberR1 := rect(absorber_width, width).transl(-1 * length  + 3.5*absorber_width,0,0)
AbsorberR2 := rect(absorber_width, width).transl(-1 * length  + 2.5*absorber_width,0,0)
AbsorberR3 := rect(absorber_width, width).transl(-1 * length  + 1.5*absorber_width,0,0)
AbsorberR4 := rect(absorber_width, width).transl(-1 * length  + 0.5*absorber_width,0,0)
AbsorberR := AbsorberR1.Add(AbsorberR2).Add(AbsorberR3).Add(AbsorberR4)

Generator := rect(generator_w, width).transl(length-4*absorber_width-50e-9,0,0)
Sensor1 := rect(sensor_width, width).transl({sensor_1},0,0)
Sensor2 := rect(sensor_width, width).transl({sensor_2},0,0)
Sensor3 := rect(sensor_width, width).transl({sensor_3},0,0)

DefRegion(1, Generator)
DefRegion(2, Sensor1)
DefRegion(3, Sensor2)
DefRegion(4, Sensor3)

DefRegion(5, AbsorberL1)
DefRegion(6, AbsorberL2)
DefRegion(7, AbsorberL3)
DefRegion(8, AbsorberL4)

DefRegion(9, AbsorberR1)
DefRegion(10, AbsorberR2)
DefRegion(11, AbsorberR3)
DefRegion(12, AbsorberR4)

alpha.SetRegion(5, alpha_0 + (alpha_max - alpha_0) * Pow(0.25,2))
alpha.SetRegion(6, alpha_0 + (alpha_max - alpha_0) * Pow(0.5,2))
alpha.SetRegion(7, alpha_0 + (alpha_max - alpha_0) * Pow(0.75,2))
alpha.SetRegion(8, alpha_max)

alpha.SetRegion(9, alpha_0 + (alpha_max - alpha_0) * Pow(0.25,2))
alpha.SetRegion(10, alpha_0 + (alpha_max - alpha_0) * Pow(0.5,2))
alpha.SetRegion(11, alpha_0 + (alpha_max - alpha_0) * Pow(0.75,2))
alpha.SetRegion(12, alpha_max)

m = uniform(0,0,1)
relax()

B_ext.SetRegion(1, vector(etaamp * B0 * sin(2*pi*frequency*t), -eta * etaamp * B0 * cos(2*pi*frequency*t), 0))

mxG := m.Comp(0).Region(1)
myG := m.Comp(1).Region(1)
mxS1 := m.Comp(0).Region(2)
myS1 := m.Comp(1).Region(2)
mxS2 := m.Comp(0).Region(3)
myS2 := m.Comp(1).Region(3)
mxS3 := m.Comp(0).Region(4)
myS3 := m.Comp(1).Region(4)

Tableaddvar(mxS1.Average(), "mxS1", "")
Tableaddvar(myS1.Average(), "myS1", "")
Tableaddvar(mxS2.Average(), "mxS2", "")
Tableaddvar(myS2.Average(), "myS2", "")
Tableaddvar(mxS3.Average(), "mxS3", "")
Tableaddvar(myS3.Average(), "myS3", "")
Tableaddvar(hypot(mxG.Average(), myG.Average()), "ampG", "")
Tableaddvar(hypot(mxS1.Average(), myS1.Average()), "ampS1", "")
Tableaddvar(hypot(mxS2.Average(), myS2.Average()), "ampS2", "")
Tableaddvar(hypot(mxS3.Average(), myS3.Average()), "ampS3", "")
tableautosave(5e-13)

run(3e-9)"""
    table_p, _ = run_mumax3(script, "wavelength_calc", verbose=False)
    return table_p


def compute_adder(name, frequency, wavelength, eta, thresholdOI, inX, inY, inCi, cellsize, version):
    runstr = ""
    if version == "v1":
        runstr = "//"
    elif version == "v2":
        runstr = ""
    script = f"""
B0 := 4e-3
Msat = 1.1e6
Aex = 18.5e-12
alpha = 0.004
Ku1 = 8.3e5
AnisU = vector(0, 0, 1)
eta := {eta}
etaamp := 1/(sqrt(1+eta*eta))
alpha_0 := 0.004
alpha_max := 0.75

theta := 25.84*pi/180
wavelength := {wavelength}
frequency := {frequency}
width := 40e-9
d1 := 6 * wavelength
d2 := 16 * wavelength
d3 := 9 * wavelength
d4 := 1 * wavelength
d5 := 1 * wavelength
x1 := 0.5 *d1 *cos(theta)
h1 := 0.5 *d1*sin(theta)
x2 := 0.5 *d2 *cos(theta)
h2 := 0.5 *d2*sin(theta)
sensorwidth := 0.1 * wavelength
absorberwidth := 0.75 * wavelength
deltax := -0.5 * width * sin(theta)
deltay := -0.5 * width * cos(theta) + 0.5 * width
deltaxabs := 0.5 * absorberwidth * cos(theta)
deltayabs := 0.5 * absorberwidth * sin(theta)
deltat := 5e-10
t_switch := 5e-9
    
cellsizex := {cellsize}
cellsizey := {cellsize}
xmaxsize := 2*x1+d5+d4+10*cellsizex
ymaxsize := 2*h2 + 10*cellsizey
setcellsize({cellsize}, {cellsize}, 1e-9)
setgridsize(1536,768,1)

thresholdOI := {thresholdOI}
phaseX := 0.0
phaseY :=0.0
phaseCi := 0.0

if {inX} == 1{{
	phaseX = pi
}}
if {inY} == 1{{
	phaseY = pi
}}
if {inCi} == 1{{
	phaseCi = pi
}}
phaseI := 0.0

Region1 := rect(d1,width).RotZ(-theta).transl(-x1-deltax,-h1-deltay,0)
Region2 := rect(d1,width).RotZ(-theta).transl(x1+deltax,h1+deltay,0)
Region3 := rect(d1,width).RotZ(theta).transl(x1+deltax,-h1-deltay,0)
Region4 := rect(d1,width).RotZ(theta).transl(-x1-deltax,h1+deltay,0)
Region5 := rect(d5,width).transl(-0.5*d5-2*x1-deltax,0,0)
Region6 := rect(d3,width).transl(0.5*d3 +2*x1+deltax,0,0)
Region7 := rect(d2,width).RotZ(theta).transl(-x2-deltax,h2+deltay,0)
Region8 := rect(d2,width).RotZ(-theta).transl(-x2-deltax,-h2-deltay,0)
Region9 := rect(d2,width).RotZ(-theta).transl(x2+deltax,h2+deltay,0)
Region10 := rect(d5,width).transl(-0.5*d5 -2*x2-deltax,0,0)
Region11 := rect(d4,width).transl(0.5*d4 +d3 +2*x1+deltax,0,0)
InnerWaveguideGeometry := Region1.Add(Region2).Add(Region3).Add(Region4).Add(Region5).Add(Region6)
OuterWaveguideGeometry := Region7.Add(Region8).Add(Region9).Add(Region10).Add(Region11)

RegionX := rect(width, width).RotZ(pi/4).transl(0,d1 * sin(theta) - width * sin(theta) + deltay, 0)
RegionY := rect(width, width).RotZ(pi/4).transl(0,-d1 * sin(theta) + width * sin(theta) - deltay, 0)
RegionI := rect(width, width).RotZ(pi/4).transl(0,-d2 * sin(theta) + width * sin(theta) - deltay, 0)
RegionCi:= rect(width, width).RotZ(pi/4).transl(0,d2 * sin(theta) - width * sin(theta) + deltay, 0)
RegionO := rect(sensorwidth, width).transl(-d5-2*x1-deltax+0.5*sensorwidth, 0,0)
RegionSum := rect(sensorwidth, width).transl(-d5-2*x2-deltax+0.5*sensorwidth, 0,0)
RegionCo:= rect(sensorwidth, width).transl(d4+d3+2*x1+deltax-0.5*sensorwidth,0,0)
Input_geometry := RegionX.Add(RegionY).Add(RegionI).Add(RegionCi)
Output_geometry:= RegionO.Add(RegionSum).Add(RegionCo)

Absorber1o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-0.5*absorberwidth,0,0)
Absorber2o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-1.5*absorberwidth,0,0)
Absorber3o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-2.5*absorberwidth,0,0)
Absorber4o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-3.5*absorberwidth,0,0)
Absorber5o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-4.5*absorberwidth,0,0)
Absorber6o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-5.5*absorberwidth,0,0)
AbsorberO_geom := Absorber1o.Add(Absorber2o).Add(Absorber3o).Add(Absorber4o).Add(Absorber5o).Add(Absorber6o)

Absorber1s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-0.5*absorberwidth,0,0)
Absorber2s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-1.5*absorberwidth,0,0)
Absorber3s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-2.5*absorberwidth,0,0)
Absorber4s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-3.5*absorberwidth,0,0)
Absorber5s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-4.5*absorberwidth,0,0)
Absorber6s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-5.5*absorberwidth,0,0)
AbsorberS_geom := Absorber1s.Add(Absorber2s).Add(Absorber3s).Add(Absorber4s).Add(Absorber5s).Add(Absorber6s)

Absorber1co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+0.5*absorberwidth,0,0)
Absorber2co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+1.5*absorberwidth,0,0)
Absorber3co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+2.5*absorberwidth,0,0)
Absorber4co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+3.5*absorberwidth,0,0)
Absorber5co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+4.5*absorberwidth,0,0)
Absorber6co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+5.5*absorberwidth,0,0)
AbsorberCo_geom := Absorber1co.Add(Absorber2co).Add(Absorber3co).Add(Absorber4co).Add(Absorber5co).Add(Absorber6co)

Absorber1i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+deltaxabs,-2*h2-deltay-deltayabs,0)
Absorber2i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+3*deltaxabs,-2*h2-deltay-3*deltayabs,0)
Absorber3i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+5*deltaxabs,-2*h2-deltay-5*deltayabs,0)
Absorber4i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+7*deltaxabs,-2*h2-deltay-7*deltayabs,0)
Absorber5i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+9*deltaxabs,-2*h2-deltay-9*deltayabs,0)
Absorber6i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+11*deltaxabs,-2*h2-deltay-11*deltayabs,0)
AbsorberI_geom := Absorber1i.Add(Absorber2i).Add(Absorber3i).Add(Absorber4i).Add(Absorber5i).Add(Absorber6i)

Absorber_geom := AbsorberS_geom.Add(AbsorberO_geom).Add(AbsorberCo_geom).Add(AbsorberI_geom)

geometry_full_adder := InnerWaveguideGeometry.Add(OuterWaveguideGeometry).Add(Absorber_geom)

SetGeom(geometry_full_adder)
saveas(geom, "adder_geom")

DefRegion(10, Absorber1o)
DefRegion(11, Absorber2o)
DefRegion(12, Absorber3o)
DefRegion(13, Absorber4o)
DefRegion(14, Absorber5o)
DefRegion(15, Absorber6o)

DefRegion(20, Absorber1s)
DefRegion(21, Absorber2s)
DefRegion(22, Absorber3s)
DefRegion(23, Absorber4s)
DefRegion(24, Absorber5s)
DefRegion(25, Absorber6s)

DefRegion(30, Absorber1co)
DefRegion(31, Absorber2co)
DefRegion(32, Absorber3co)
DefRegion(33, Absorber4co)
DefRegion(34, Absorber5co)
DefRegion(35, Absorber6co)

DefRegion(40, Absorber1i)
DefRegion(41, Absorber2i)
DefRegion(42, Absorber3i)
DefRegion(43, Absorber4i)
DefRegion(44, Absorber5i)
DefRegion(45, Absorber6i)

delta_alpha := alpha_max - alpha_0
alpha.SetRegion(10, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(11, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(12, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(13, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(14, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(15, alpha_max)

alpha.SetRegion(20, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(21, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(22, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(23, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(24, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(25, alpha_max)

alpha.SetRegion(30, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(31, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(32, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(33, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(34, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(35, alpha_max)

alpha.SetRegion(40, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(41, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(42, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(43, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(44, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(45, alpha_max)

m = uniform(0,0,1)
relax()

saveas(m, "m_start")

DefRegion(1, RegionX)
DefRegion(2, RegionY)
DefRegion(3, RegionCi)

DefRegion(4, RegionO)
DefRegion(5, RegionI)

DefRegion(6, RegionSum)
DefRegion(7, RegionCo)

B_ext.SetRegion(1, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseX), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseX), 0))
B_ext.SetRegion(2, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseY), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseY), 0))
B_ext.SetRegion(3, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseCi), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseCi), 0))

sensorsize := (sensorwidth * width) / (cellsizex * cellsizey)
inputsize := (width*width) / (cellsizex * cellsizey)

mxO := m.Comp(0).Region(4)
myO := m.Comp(1).Region(4)
mxS := m.Comp(0).Region(6)
myS := m.Comp(1).Region(6)
mxCo:= m.Comp(0).Region(7)
myCo:= m.Comp(1).Region(7)
mxX:= m.Comp(0).Region(1)
myX:= m.Comp(1).Region(1)
mxY:= m.Comp(0).Region(2)
myY:= m.Comp(1).Region(2)
mxCi:= m.Comp(0).Region(3)
myCi:= m.Comp(1).Region(3)
mxI := m.Comp(0).Region(5)
myI := m.Comp(1).Region(5)

//(1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))

//B_ext.SetRegion(5, vector(etaamp * B0 * sin(2*pi*frequency*t + pi*(1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))), -eta * etaamp * B0 * cos(2*pi*frequency*t + pi * (1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))),0))
B_ext.SetRegion(5, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseI), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseI),0))

TableAdd(m.Region(4))
TableAdd(m.Region(7))
TableAdd(m.Region(6))
TableAdd(m.Region(1))
TableAddVar(sqrt((Sum(Mul(mxO,mxO)) + Sum(Mul(myO,myO)))/sensorsize),"amplitudeO","")
TableAddVar(sqrt((Sum(Mul(mxS,mxS)) + Sum(Mul(myS,myS)))/sensorsize),"amplitudeS","")
TableAddVar(sqrt((Sum(Mul(mxX,mxX)) + Sum(Mul(myX,myX)))/inputsize),"amplitudeX","")
TableAddVar(sqrt((Sum(Mul(mxY,mxY)) + Sum(Mul(myY,myY)))/inputsize),"amplitudeY","")
TableAddVar(sqrt((Sum(Mul(mxI,mxI)) + Sum(Mul(myI,myI)))/inputsize),"amplitudeI","")
TableAddVar(sqrt((Sum(Mul(mxCi,mxCi)) + Sum(Mul(myCi,myCi)))/inputsize),"amplitudeCi","")
TableAddVar(Sum(mxCo)/sensorsize, "mxCo", "")
TableAddVar(Sum(myCo)/sensorsize, "myCo", "")
TableAddVar(hypot(mxO.Average(), myO.Average()), "ampOcoh", "")
TableAddVar(hypot(mxS.Average(), myS.Average()), "ampScoh", "")
TableAddVar(hypot(mxX.Average(), myX.Average()), "ampXcoh", "")
TableAddVar(hypot(mxY.Average(), myY.Average()), "ampYcoh", "")
TableAddVar(hypot(mxI.Average(), myI.Average()), "ampIcoh", "")
TableAddVar(hypot(mxCi.Average(), myCi.Average()), "ampCicoh", "")
Tableautosave(1e-12)
//Autosave(m, 1e-12)

{runstr}run(2e-9)

runwhile(thresholdOI >= hypot(mxO.Average(), myO.Average()) && t < 4e-9)

if thresholdOI <= hypot(mxO.Average(), myO.Average()) {{
	phaseI = pi
	t_switch := t
	
	B_ext.SetRegion(5, vector(etaamp * B0 * sin(2*pi*frequency*t + pi*(1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))), -eta * etaamp * B0 * cos(2*pi*frequency*t + pi * (1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))),0))
	run(4e-9 - t_switch)
}}else{{}}"""
    table_pa, table_txt = run_mumax3(script, name, verbose=False)

    return table_pa, table_txt


#(X, Y, Ci)

def write_to_folder(name, folder_name, folder_name_out):
    input_path = "./" + folder_name + ".out" + r"/table.txt"
    input_file = open(input_path, "r")
    table = input_file.read()
    output_path = "./" + folder_name + ".tables/" + folder_name_out + "/" + name + ".txt"
    output_file = open(output_path, "w")
    output_file.write(table)


def write_table_to_folder(table, folder_name, sim_number, table_number, frequency, eta, cellsize):
    output_path = "./" + folder_name + ".tables/sim" + sim_number + f"/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize/1e-9:.2f}nm_" + table_number + ".txt"
    output_file = open(output_path, "w")
    output_file.write(table)


def mumax3_output_path(out_folder):
    return "./" + out_folder + ".out/table.txt"


def output_path_text(out_folder, table_number, sim_number, frequency, eta, cellsize):
    path = "./" + out_folder + ".tables/sim" + sim_number + f"/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize/1e-9:.2f}nm_" + table_number + ".txt"
    return path


def output_path_fig(out_folder, table_number, sim_number, frequency, eta, cellsize):
    path = "./" + out_folder + ".tables/sim" + sim_number + f"/figure_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize/1e-9:.2f}nm_" + table_number + ".png"
    return path


def plot_and_save(out_folder, table_number, sim_number, frequency, eta, cellsize):
    table_adder = read_mumax3_table(output_path_text(out_folder, table_number, sim_number, frequency, eta, cellsize))

    plt.figure()

    nanosecond = 1e-9
    plt.plot(table_adder["t"] / nanosecond, table_adder["ampOcoh"], label="O")
    plt.plot(table_adder["t"] / nanosecond, table_adder["ampScoh"], label="Sum")
    plt.plot(table_adder["t"] / nanosecond, table_adder["ampXcoh"], label="X")
    plt.plot(table_adder["t"] / nanosecond, table_adder["ampYcoh"], label="Y")
    plt.plot(table_adder["t"] / nanosecond, table_adder["ampIcoh"], label="I")
    plt.plot(table_adder["t"] / nanosecond, table_adder["ampCicoh"], label="Carry-In")

    plt.xlabel("Time (ns)")
    plt.ylabel("Amplitude")
    plt.legend()

    plt.savefig(output_path_fig(out_folder, table_number, sim_number, frequency, eta, cellsize), dpi=300, bbox_inches="tight")


def save_data(folder_name, sim_number, eta, wavelength, frequency, thresholdOI, cellsize, version):
    runstr = ""
    if version == "v1":
        runstr = "//"
    elif version == "v2":
        runstr = ""
    data = f"""
B0 := 4e-3
Msat = 1.1e6
Aex = 18.5e-12
alpha = 0.004
Ku1 = 8.3e5
AnisU = vector(0, 0, 1)
eta := {eta}
etaamp := 1/(sqrt(1+eta*eta))
alpha_0 := 0.004
alpha_max := 0.75

theta := 25.84*pi/180
wavelength := {wavelength}
frequency := {frequency}
width := 40e-9
d1 := 6 * wavelength
d2 := 16 * wavelength
d3 := 9 * wavelength
d4 := 1 * wavelength
d5 := 1 * wavelength
x1 := 0.5 *d1 *cos(theta)
h1 := 0.5 *d1*sin(theta)
x2 := 0.5 *d2 *cos(theta)
h2 := 0.5 *d2*sin(theta)
sensorwidth := 0.1 * wavelength
absorberwidth := 0.75 * wavelength
deltax := -0.5 * width * sin(theta)
deltay := -0.5 * width * cos(theta) + 0.5 * width
deltaxabs := 0.5 * absorberwidth * cos(theta)
deltayabs := 0.5 * absorberwidth * sin(theta)
deltat := 5e-10
t_switch := 5e-9
    
cellsizex := {cellsize}
cellsizey := {cellsize}
xmaxsize := 2*x1+d5+d4+10*cellsizex
ymaxsize := 2*h2 + 10*cellsizey
setcellsize({cellsize}, {cellsize}, 1e-9)
setgridsize(1536,768,1)

thresholdOI := {thresholdOI}
phaseX := 0.0
phaseY :=0.0
phaseCi := 0.0

if inX == 1{{
	phaseX = pi
}}
if inY == 1{{
	phaseY = pi
}}
if inCi == 1{{
	phaseCi = pi
}}
phaseI := 0.0

Region1 := rect(d1,width).RotZ(-theta).transl(-x1-deltax,-h1-deltay,0)
Region2 := rect(d1,width).RotZ(-theta).transl(x1+deltax,h1+deltay,0)
Region3 := rect(d1,width).RotZ(theta).transl(x1+deltax,-h1-deltay,0)
Region4 := rect(d1,width).RotZ(theta).transl(-x1-deltax,h1+deltay,0)
Region5 := rect(d5,width).transl(-0.5*d5-2*x1-deltax,0,0)
Region6 := rect(d3,width).transl(0.5*d3 +2*x1+deltax,0,0)
Region7 := rect(d2,width).RotZ(theta).transl(-x2-deltax,h2+deltay,0)
Region8 := rect(d2,width).RotZ(-theta).transl(-x2-deltax,-h2-deltay,0)
Region9 := rect(d2,width).RotZ(-theta).transl(x2+deltax,h2+deltay,0)
Region10 := rect(d5,width).transl(-0.5*d5 -2*x2-deltax,0,0)
Region11 := rect(d4,width).transl(0.5*d4 +d3 +2*x1+deltax,0,0)
InnerWaveguideGeometry := Region1.Add(Region2).Add(Region3).Add(Region4).Add(Region5).Add(Region6)
OuterWaveguideGeometry := Region7.Add(Region8).Add(Region9).Add(Region10).Add(Region11)

RegionX := rect(width, width).RotZ(pi/4).transl(0,d1 * sin(theta) - width * sin(theta) + deltay, 0)
RegionY := rect(width, width).RotZ(pi/4).transl(0,-d1 * sin(theta) + width * sin(theta) - deltay, 0)
RegionI := rect(width, width).RotZ(pi/4).transl(0,-d2 * sin(theta) + width * sin(theta) - deltay, 0)
RegionCi:= rect(width, width).RotZ(pi/4).transl(0,d2 * sin(theta) - width * sin(theta) + deltay, 0)
RegionO := rect(sensorwidth, width).transl(-d5-2*x1-deltax+0.5*sensorwidth, 0,0)
RegionSum := rect(sensorwidth, width).transl(-d5-2*x2-deltax+0.5*sensorwidth, 0,0)
RegionCo:= rect(sensorwidth, width).transl(d4+d3+2*x1+deltax-0.5*sensorwidth,0,0)
Input_geometry := RegionX.Add(RegionY).Add(RegionI).Add(RegionCi)
Output_geometry:= RegionO.Add(RegionSum).Add(RegionCo)

Absorber1o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-0.5*absorberwidth,0,0)
Absorber2o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-1.5*absorberwidth,0,0)
Absorber3o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-2.5*absorberwidth,0,0)
Absorber4o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-3.5*absorberwidth,0,0)
Absorber5o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-4.5*absorberwidth,0,0)
Absorber6o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-5.5*absorberwidth,0,0)
AbsorberO_geom := Absorber1o.Add(Absorber2o).Add(Absorber3o).Add(Absorber4o).Add(Absorber5o).Add(Absorber6o)

Absorber1s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-0.5*absorberwidth,0,0)
Absorber2s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-1.5*absorberwidth,0,0)
Absorber3s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-2.5*absorberwidth,0,0)
Absorber4s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-3.5*absorberwidth,0,0)
Absorber5s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-4.5*absorberwidth,0,0)
Absorber6s:= rect(absorberwidth,width).transl(-d5-2*x2-deltax-5.5*absorberwidth,0,0)
AbsorberS_geom := Absorber1s.Add(Absorber2s).Add(Absorber3s).Add(Absorber4s).Add(Absorber5s).Add(Absorber6s)

Absorber1co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+0.5*absorberwidth,0,0)
Absorber2co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+1.5*absorberwidth,0,0)
Absorber3co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+2.5*absorberwidth,0,0)
Absorber4co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+3.5*absorberwidth,0,0)
Absorber5co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+4.5*absorberwidth,0,0)
Absorber6co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+5.5*absorberwidth,0,0)
AbsorberCo_geom := Absorber1co.Add(Absorber2co).Add(Absorber3co).Add(Absorber4co).Add(Absorber5co).Add(Absorber6co)

Absorber1i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+deltaxabs,-2*h2-deltay-deltayabs,0)
Absorber2i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+3*deltaxabs,-2*h2-deltay-3*deltayabs,0)
Absorber3i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+5*deltaxabs,-2*h2-deltay-5*deltayabs,0)
Absorber4i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+7*deltaxabs,-2*h2-deltay-7*deltayabs,0)
Absorber5i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+9*deltaxabs,-2*h2-deltay-9*deltayabs,0)
Absorber6i:= rect(absorberwidth, width).RotZ(-theta).transl(-deltax+11*deltaxabs,-2*h2-deltay-11*deltayabs,0)
AbsorberI_geom := Absorber1i.Add(Absorber2i).Add(Absorber3i).Add(Absorber4i).Add(Absorber5i).Add(Absorber6i)

Absorber_geom := AbsorberS_geom.Add(AbsorberO_geom).Add(AbsorberCo_geom).Add(AbsorberI_geom)

geometry_full_adder := InnerWaveguideGeometry.Add(OuterWaveguideGeometry).Add(Absorber_geom)

SetGeom(geometry_full_adder)
saveas(geom, "adder_geom")

DefRegion(10, Absorber1o)
DefRegion(11, Absorber2o)
DefRegion(12, Absorber3o)
DefRegion(13, Absorber4o)
DefRegion(14, Absorber5o)
DefRegion(15, Absorber6o)

DefRegion(20, Absorber1s)
DefRegion(21, Absorber2s)
DefRegion(22, Absorber3s)
DefRegion(23, Absorber4s)
DefRegion(24, Absorber5s)
DefRegion(25, Absorber6s)

DefRegion(30, Absorber1co)
DefRegion(31, Absorber2co)
DefRegion(32, Absorber3co)
DefRegion(33, Absorber4co)
DefRegion(34, Absorber5co)
DefRegion(35, Absorber6co)

DefRegion(40, Absorber1i)
DefRegion(41, Absorber2i)
DefRegion(42, Absorber3i)
DefRegion(43, Absorber4i)
DefRegion(44, Absorber5i)
DefRegion(45, Absorber6i)

delta_alpha := alpha_max - alpha_0
alpha.SetRegion(10, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(11, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(12, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(13, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(14, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(15, alpha_max)

alpha.SetRegion(20, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(21, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(22, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(23, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(24, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(25, alpha_max)

alpha.SetRegion(30, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(31, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(32, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(33, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(34, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(35, alpha_max)

alpha.SetRegion(40, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(41, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(42, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(43, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(44, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(45, alpha_max)

m = uniform(0,0,1)
relax()

saveas(m, "m_start")

DefRegion(1, RegionX)
DefRegion(2, RegionY)
DefRegion(3, RegionCi)

DefRegion(4, RegionO)
DefRegion(5, RegionI)

DefRegion(6, RegionSum)
DefRegion(7, RegionCo)

B_ext.SetRegion(1, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseX), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseX), 0))
B_ext.SetRegion(2, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseY), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseY), 0))
B_ext.SetRegion(3, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseCi), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseCi), 0))

sensorsize := (sensorwidth * width) / (cellsizex * cellsizey)
inputsize := (width*width) / (cellsizex * cellsizey)

mxO := m.Comp(0).Region(4)
myO := m.Comp(1).Region(4)
mxS := m.Comp(0).Region(6)
myS := m.Comp(1).Region(6)
mxCo:= m.Comp(0).Region(7)
myCo:= m.Comp(1).Region(7)
mxX:= m.Comp(0).Region(1)
myX:= m.Comp(1).Region(1)
mxY:= m.Comp(0).Region(2)
myY:= m.Comp(1).Region(2)
mxCi:= m.Comp(0).Region(3)
myCi:= m.Comp(1).Region(3)
mxI := m.Comp(0).Region(5)
myI := m.Comp(1).Region(5)

//(1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))

//B_ext.SetRegion(5, vector(etaamp * B0 * sin(2*pi*frequency*t + pi*(1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))), -eta * etaamp * B0 * cos(2*pi*frequency*t + pi * (1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))),0))
B_ext.SetRegion(5, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseI), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseI),0))

TableAdd(m.Region(4))
TableAdd(m.Region(7))
TableAdd(m.Region(6))
TableAdd(m.Region(1))
TableAddVar(sqrt((Sum(Mul(mxO,mxO)) + Sum(Mul(myO,myO)))/sensorsize),"amplitudeO","")
TableAddVar(sqrt((Sum(Mul(mxS,mxS)) + Sum(Mul(myS,myS)))/sensorsize),"amplitudeS","")
TableAddVar(sqrt((Sum(Mul(mxX,mxX)) + Sum(Mul(myX,myX)))/inputsize),"amplitudeX","")
TableAddVar(sqrt((Sum(Mul(mxY,mxY)) + Sum(Mul(myY,myY)))/inputsize),"amplitudeY","")
TableAddVar(sqrt((Sum(Mul(mxI,mxI)) + Sum(Mul(myI,myI)))/inputsize),"amplitudeI","")
TableAddVar(sqrt((Sum(Mul(mxCi,mxCi)) + Sum(Mul(myCi,myCi)))/inputsize),"amplitudeCi","")
TableAddVar(Sum(mxCo)/sensorsize, "mxCo", "")
TableAddVar(Sum(myCo)/sensorsize, "myCo", "")
TableAddVar(hypot(mxO.Average(), myO.Average()), "ampOcoh", "")
TableAddVar(hypot(mxS.Average(), myS.Average()), "ampScoh", "")
TableAddVar(hypot(mxX.Average(), myX.Average()), "ampXcoh", "")
TableAddVar(hypot(mxY.Average(), myY.Average()), "ampYcoh", "")
TableAddVar(hypot(mxI.Average(), myI.Average()), "ampIcoh", "")
TableAddVar(hypot(mxCi.Average(), myCi.Average()), "ampCicoh", "")
Tableautosave(1e-12)
//Autosave(m, 1e-12)

{runstr}run(2e-9)

runwhile(thresholdOI >= hypot(mxO.Average(), myO.Average()) && t < 4e-9)

if thresholdOI <= hypot(mxO.Average(), myO.Average()) {{
	phaseI = pi
	t_switch := t
	
	B_ext.SetRegion(5, vector(etaamp * B0 * sin(2*pi*frequency*t + pi*(1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))), -eta * etaamp * B0 * cos(2*pi*frequency*t + pi * (1/deltat * ((t - t_switch)*heaviside(t - t_switch) - (t - t_switch - deltat) * heaviside(t - t_switch - deltat)))),0))
	run(4e-9 - t_switch)
}}else{{}}
    """
    out_file = open("./" + folder_name + ".tables/sim" + sim_number + "/data.txt", "w")
    out_file.write(data)


def compute_inner_xor(wavelength, frequency, eta, name, inX, inY, cellsize):
    script = f"""
B0 := 4e-3
Msat = 1.1e6
Aex = 18.5e-12
alpha = 0.004
Ku1 = 8.3e5
AnisU = vector(0, 0, 1)
eta := {eta}
etaamp := 1/(sqrt(1+eta*eta))
alpha_0 := 0.004
alpha_max := 0.75

theta := 25.84*pi/180
wavelength := {wavelength}
frequency := {frequency}
width := 40e-9
d1 := 6 * wavelength
d2 := 16 * wavelength
d3 := 9 * wavelength
d4 := 1 * wavelength
d5 := 1 * wavelength
x1 := 0.5 *d1 *cos(theta)
h1 := 0.5 *d1*sin(theta)
x2 := 0.5 *d2 *cos(theta)
h2 := 0.5 *d2*sin(theta)
sensorwidth := 0.1 * wavelength
absorberwidth := 0.75 * wavelength
deltax := -0.5 * width * sin(theta)
deltay := -0.5 * width * cos(theta) + 0.5 * width

cellsizex := {cellsize}
cellsizey := {cellsize}
xmaxsize := 2*x1+d5+d4+10*cellsizex
ymaxsize := 2*h2 + 10*cellsizey
setcellsize({cellsize}, {cellsize}, 1e-9)
setgridsize(768,384,1)

inX := 1
inY := 0
phaseX := 0.0
phaseY := 0.0

if {inX} == 1{{
	phaseX = pi
}}
if {inY} == 1{{
	phaseY = pi
}}


Region1 := rect(d1,width).RotZ(-theta).transl(-x1-deltax,-h1-deltay,0)
Region2 := rect(d1,width).RotZ(-theta).transl(x1+deltax,h1+deltay,0)
Region3 := rect(d1,width).RotZ(theta).transl(x1+deltax,-h1-deltay,0)
Region4 := rect(d1,width).RotZ(theta).transl(-x1-deltax,h1+deltay,0)
Region5 := rect(d5,width).transl(-0.5*d5-2*x1-deltax,0,0)
Region6 := rect(d3,width).transl(0.5*d3 +2*x1+deltax,0,0)
Region11 := rect(d4,width).transl(0.5*d4 +d3 +2*x1+deltax,0,0)
Inner_xor_geom := Region1.Add(Region2).Add(Region3).Add(Region4).Add(Region5).Add(Region6).Add(Region11)

RegionX := rect(width, width).RotZ(pi/4).transl(0,d1 * sin(theta) - width * sin(theta) + deltay, 0)
RegionY := rect(width, width).RotZ(pi/4).transl(0,-d1 * sin(theta) + width * sin(theta) - deltay, 0)
RegionO := rect(sensorwidth, width).transl(-d5-2*x1-deltax+0.5*sensorwidth, 0,0)
RegionCo:= rect(sensorwidth, width).transl(d4+d3+2*x1+deltax-0.5*sensorwidth,0,0)
Input_geometry := RegionX.Add(RegionY)
Output_geometry:= RegionO.Add(RegionCo)

Absorber1o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-0.5*absorberwidth,0,0)
Absorber2o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-1.5*absorberwidth,0,0)
Absorber3o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-2.5*absorberwidth,0,0)
Absorber4o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-3.5*absorberwidth,0,0)
Absorber5o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-4.5*absorberwidth,0,0)
Absorber6o:= rect(absorberwidth,width).transl(-d5-2*x1-deltax-5.5*absorberwidth,0,0)
AbsorberO_geom := Absorber1o.Add(Absorber2o).Add(Absorber3o).Add(Absorber4o).Add(Absorber5o).Add(Absorber6o)

Absorber1co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+0.5*absorberwidth,0,0)
Absorber2co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+1.5*absorberwidth,0,0)
Absorber3co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+2.5*absorberwidth,0,0)
Absorber4co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+3.5*absorberwidth,0,0)
Absorber5co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+4.5*absorberwidth,0,0)
Absorber6co:= rect(absorberwidth,width).transl(d4+d3+2*x1+deltax+5.5*absorberwidth,0,0)
AbsorberCo_geom := Absorber1co.Add(Absorber2co).Add(Absorber3co).Add(Absorber4co).Add(Absorber5co).Add(Absorber6co)
Absorber_geom := AbsorberO_geom.Add(AbsorberCo_geom)

geometry_inner_xor := Inner_xor_geom.Add(AbsorberO_geom).Add(AbsorberCo_geom)

SetGeom(geometry_inner_xor)
saveas(geom, "inner_xor_geom")

DefRegion(8, Absorber1o)
DefRegion(9, Absorber2o)
DefRegion(10, Absorber3o)
DefRegion(11, Absorber4o)
DefRegion(12, Absorber5o)
DefRegion(13, Absorber6o)

DefRegion(16, Absorber1co)
DefRegion(17, Absorber2co)
DefRegion(18, Absorber3co)
DefRegion(19, Absorber4co)
DefRegion(20, Absorber5co)
DefRegion(21, Absorber6co)

delta_alpha := alpha_max - alpha_0
alpha.SetRegion(8, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(9, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(10, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(11, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(12, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(13, alpha_max)

alpha.SetRegion(16, alpha_0 + (alpha_max - alpha_0) * Pow(1/6,2))
alpha.SetRegion(17, alpha_0 + (alpha_max - alpha_0) * Pow(2/6,2))
alpha.SetRegion(18, alpha_0 + (alpha_max - alpha_0) * Pow(3/6,2))
alpha.SetRegion(19, alpha_0 + (alpha_max - alpha_0) * Pow(4/6,2))
alpha.SetRegion(20, alpha_0 + (alpha_max - alpha_0) * Pow(5/6,2))
alpha.SetRegion(21, alpha_max)

m = uniform(0,0,1)
relax()

saveas(m, "m_start")

DefRegion(1, RegionX)
DefRegion(2, RegionY)

DefRegion(3, RegionO)

B_ext.SetRegion(1, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseX), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseX), 0))
B_ext.SetRegion(2, vector(etaamp * B0 * sin(2*pi*frequency*t+phaseY), -eta * etaamp * B0 * cos(2*pi*frequency*t+phaseY), 0))

sensorsize := (sensorwidth * width) / (cellsizex * cellsizey)

mxO := m.Comp(0).Region(3)
myO := m.Comp(1).Region(3)

TableAddVar(hypot(mxO.Average(), myO.Average()), "ampOcoh", "")
TableAddVar(sqrt((Sum(Mul(mxO,mxO)) + Sum(Mul(myO,myO)))/sensorsize),"amplitudeO","")
Tableautosave(1e-12)
//Autosave(m, 1e-12)

run(3e-9)
    """
    table_pandas, table_text = run_mumax3(script, name, verbose=False)

    return table_pandas, table_text


def get_thresholdOI(wavelength, frequency, eta, sim_number, folder_name, cellsize):
    name = "inner_xor"
    table_00_pandas, table_00_text = compute_inner_xor(wavelength, frequency, eta, name, 0, 0, cellsize)
    table_10_pandas, table_10_text = compute_inner_xor(wavelength, frequency, eta, name, 1, 0, cellsize)
    maximum = table_00_pandas.loc[(table_00_pandas["t"] >= 2e-9), "ampOcoh"].max()
    minimum = table_10_pandas.loc[(table_10_pandas["t"] >= 2e-9), "ampOcoh"].max()
    threshold = 0.5 * (maximum + minimum)
    write_table_to_folder(table_00_text, folder_name, sim_number, "00xor", frequency, eta, cellsize)
    write_table_to_folder(table_10_text, folder_name, sim_number, "10xor", frequency, eta, cellsize)
    return threshold


def compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, inX, inY, inCi, cellsize, version):
    tablep, tabletxt = compute_adder(folder_name, frequency, wavelength, eta, thresholdOI, inX, inY, inCi, cellsize, version)
    table_number = str(inX) + str(inY) + str(inCi)
    write_table_to_folder(tabletxt, folder_name, sim_number, table_number, frequency, eta, cellsize)
    plot_and_save(folder_name, table_number, sim_number, frequency, eta, cellsize)
    print("computed"+table_number)


def run_simulation(folder_name, frequency, eta, sensor_positions, width, cellsize, t_start, t_end, version):
    print("start")
    sim_file_in = open("./Full_adder_final.tables/sim_number_save.txt", "r")
    sim_number = sim_file_in.read()
    wavelength = getwavelength(frequency, eta, sensor_positions, width, cellsize, 1e-9, 3e-9)
    print("wavelength =", wavelength)
    print("velocity =", frequency * wavelength)
    thresholdOI = get_thresholdOI(wavelength, frequency, eta, sim_number, folder_name, cellsize)
    print("thresholdOI =", thresholdOI)
    save_data(folder_name, sim_number, eta, wavelength, frequency, thresholdOI, cellsize, version)
    compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, 0, 0, 0, cellsize, version)
    compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, 1, 0, 0, cellsize, version)
    compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, 1, 1, 0, cellsize, version)
    compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, 0, 0, 1, cellsize, version)
    compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, 1, 0, 1, cellsize, version)
    compute_table(folder_name, sim_number, frequency, wavelength, eta, thresholdOI, 1, 1, 1, cellsize, version)
    get_results(sim_number, frequency, wavelength, eta, cellsize, sensor_positions, width, t_start, t_end, thresholdOI, version)
    sim_number_increment(folder_name)


def sim_number_increment(folder_name):
    sim_file = open("./" + folder_name + ".tables/sim_number_save.txt", "r")
    sim_number_str2 = sim_file.read()
    sim_number_int = int(sim_number_str2)
    out_sim_file = open("./" + folder_name + ".tables/sim_number_save.txt", "w")
    out_sim_file.write(str(sim_number_int + 1))


def get_results(sim_num, frequency, wavelength, eta, cellsize, sensor_positions, width, t_start, t_end, thresholdOI, version):
    result_f = open(f"./Full_adder_final.tables/sim{sim_num}/results.txt", "w")
    table_in000 = read_mumax3_table(
        f"./Full_adder_final.tables/sim{sim_num}/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize / 1e-9:.2f}nm_000.txt")
    pCo000 = getphase1(table_in000, t_start, t_end, "mxCo", frequency)
    table_in100 = read_mumax3_table(
        f"./Full_adder_final.tables/sim{sim_num}/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize / 1e-9:.2f}nm_100.txt")
    pCo100 = getphase1(table_in100, t_start, t_end, "mxCo", frequency)
    table_in110 = read_mumax3_table(
        f"./Full_adder_final.tables/sim{sim_num}/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize / 1e-9:.2f}nm_110.txt")
    pCo110 = getphase1(table_in110, t_start, t_end, "mxCo", frequency)
    table_in001 = read_mumax3_table(
        f"./Full_adder_final.tables/sim{sim_num}/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize / 1e-9:.2f}nm_001.txt")
    pCo001 = getphase1(table_in001, t_start, t_end, "mxCo", frequency)
    table_in101 = read_mumax3_table(
        f"./Full_adder_final.tables/sim{sim_num}/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize / 1e-9:.2f}nm_101.txt")
    pCo101 = getphase1(table_in101, t_start, t_end, "mxCo", frequency)
    table_in111 = read_mumax3_table(
        f"./Full_adder_final.tables/sim{sim_num}/table_{frequency / 1e9:.2f}GHz_eta{eta:.2f}_cs{cellsize / 1e-9:.2f}nm_111.txt")
    pCo111 = getphase1(table_in111, t_start, t_end, "mxCo", frequency)
    avgS000 = table_in000.loc[(table_in000["t"] >= t_start) & (table_in000["t"] <= t_end), "ampScoh"].mean()
    avgS100 = table_in100.loc[(table_in100["t"] >= t_start) & (table_in100["t"] <= t_end), "ampScoh"].mean()
    avgS110 = table_in110.loc[(table_in110["t"] >= t_start) & (table_in110["t"] <= t_end), "ampScoh"].mean()
    avgS001 = table_in001.loc[(table_in001["t"] >= t_start) & (table_in001["t"] <= t_end), "ampScoh"].mean()
    avgS101 = table_in101.loc[(table_in101["t"] >= t_start) & (table_in101["t"] <= t_end), "ampScoh"].mean()
    avgS111 = table_in111.loc[(table_in111["t"] >= t_start) & (table_in111["t"] <= t_end), "ampScoh"].mean()

    minS000 = table_in000.loc[(table_in000["t"] >= t_start) & (table_in000["t"] <= t_end), "ampScoh"].min()
    minS100 = table_in100.loc[(table_in100["t"] >= t_start) & (table_in100["t"] <= t_end), "ampScoh"].min()
    minS110 = table_in110.loc[(table_in110["t"] >= t_start) & (table_in110["t"] <= t_end), "ampScoh"].min()
    minS001 = table_in001.loc[(table_in001["t"] >= t_start) & (table_in001["t"] <= t_end), "ampScoh"].min()
    minS101 = table_in101.loc[(table_in101["t"] >= t_start) & (table_in101["t"] <= t_end), "ampScoh"].min()
    minS111 = table_in111.loc[(table_in111["t"] >= t_start) & (table_in111["t"] <= t_end), "ampScoh"].min()

    maxS000 = table_in000.loc[(table_in000["t"] >= t_start) & (table_in000["t"] <= t_end), "ampScoh"].max()
    maxS100 = table_in100.loc[(table_in100["t"] >= t_start) & (table_in100["t"] <= t_end), "ampScoh"].max()
    maxS110 = table_in110.loc[(table_in110["t"] >= t_start) & (table_in110["t"] <= t_end), "ampScoh"].max()
    maxS001 = table_in001.loc[(table_in001["t"] >= t_start) & (table_in001["t"] <= t_end), "ampScoh"].max()
    maxS101 = table_in101.loc[(table_in101["t"] >= t_start) & (table_in101["t"] <= t_end), "ampScoh"].max()
    maxS111 = table_in111.loc[(table_in111["t"] >= t_start) & (table_in111["t"] <= t_end), "ampScoh"].max()

    ifSworks = if_sum_works(avgS000, avgS100, avgS110, avgS001, avgS101, avgS111)
    ifCworks = if_Co_works(pCo000, pCo100, pCo110, pCo001, pCo101, pCo111)

    result_string = f"""Simulation {sim_num}   {version}

frequency = {frequency / 1e9:.2f}e9
cellsize = {cellsize / 1e-9}e-9
width = {width}
eta = {eta}
t_start = {t_start}, t_end = {t_end}
sensor_positions = {sensor_positions}

wavelength = {wavelength}
velocity = {frequency * wavelength}
thresholdOI = {thresholdOI}

000 computed
phaseCo = {pCo000}
avgS = {avgS000}
maxS = {maxS000}, minS = {minS000}

100 computed
phaseCo = {pCo100}
avgS = {avgS100}
maxS = {maxS100}, minS = {minS100}

110 computed
phaseCo = {pCo110}
avgS = {avgS110}
maxS = {maxS110}, minS = {minS110}

001 computed
phaseCo = {pCo001}
avgS = {avgS001}
maxS = {maxS001}, minS = {minS001}

101 computed
phaseCo = {pCo101}
avgS = {avgS101}
maxS = {maxS101}, minS = {minS101}

111 computed
phaseCo = {pCo111}
avgS = {avgS111}
maxS = {maxS111}, minS = {minS111}

does Sum work?: {ifSworks}
does Carry-out work?: {ifCworks}
    """
    result_f.write(result_string)


def if_sum_works(ampS000, ampS100, ampS110, ampS001, ampS101, ampS111):
    # S high = 1
    # S low  = 0
    S_low = [ampS000, ampS110, ampS101]
    S_high =[ampS100, ampS001, ampS111]
    works_1 = True
    for s in S_low:
        for t in S_high:
            if t < s:
                works_1 = False
                break

    works_2 = True
    for s in S_low:
        for t in S_high:
            if t > s:
                works_2 = False
                break

    return works_1 or works_2


def if_Co_works(pC000, pC100, pC110, pC001, pC101, pC111):
    tableC = [pC000, pC100, pC110, pC001, pC101, pC111]
    tableC.sort()

    #0 should have a higher phase than 1

    C_is_0 = [pC000, pC100, pC001]
    table_res = []
    for c in tableC:
        is_0 = False
        for d in C_is_0:
            if c == d:
                is_0 = True
                break
        if is_0:
            table_res.append(0)
        else:
            table_res.append(1)

    count_0 = 0
    count_1 = 0
    works = False
    for f in range(0, 5):
        if table_res[f] == table_res[f+1]:
            if table_res[f] == 0:
                count_0 += 1
            if table_res[f] == 1:
                count_1 += 1
    if count_0 == 2 or count_1 == 2:
        works = True

    return works


eta = 1
sensor_positions = [0, 15e-9, 30e-9]
#deltax < lambda/2
width = 40e-9

#run_simulation("Full_adder_final", 16e9, eta, sensor_positions, width, 2e-9, 3.5e-9, 4e-9, "v2")
get_results(16, 25e9, 4.543467232761511e-08, 1, 1.5e-9, [0,15e-9, 30e-9], 40e-9, 3.5e-9,4e-9, 0.0008297771725, "v2")
#v2 waits for 2ns before turning on threshold detection
