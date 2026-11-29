def initializeParameterFile():
    param = dict()

    # ---------------- Atmósfera ----------------
    param['r0']            = 0.20
    param['L0']            = 30
    param['fractionnalR0'] = [0.45, 0.1, 0.1, 0.25, 0.1]
    param['windSpeed']     = [10, 12, 11, 15, 20]
    param['windDirection'] = [0, 72, 144, 216, 288]
    param['altitude']      = [0, 1000, 5000, 10000, 12000]
    param['r0_min'] = 0.15
    param['r0_max'] = 0.30
    param['r0_ood_min'] = 0.10
    param['r0_ood_max'] = 0.15

    # ---------------- Telescopio ----------------
    param['diameter']           = 8
    param['nSubaperture']       = 20
    param['nPixelPerSubap']     = 4
    param['resolution']         = param['nSubaperture'] * param['nPixelPerSubap']
    param['samplingTime']       = 1/1000
    param['centralObstruction'] = 0.112
    param['useSpiders']       = True
    param['spiderAngle']      = [45, 135, 225, 315]
    param['spiderThickness']  = 0.05
    param['spiderOffsetX']    = [-0.4, 0.4, 0.4, -0.4]
    param['spiderOffsetY']    = None

    # ---------------- Fuente ----------------
    param['magnitude']   = 8
    param['opticalBand'] = 'I'

    # ---------------- DM ----------------
    param['nActuator']          = param['nSubaperture'] + 1
    param['mechanicalCoupling'] = 0.45

    # ---------------- PyWFS ----------------
    param['modulation']       = 0
    param['n_pix_separation'] = 4
    param['psfCentering']     = False
    param['lightThreshold']   = 0.1
    param['postProcessing']   = 'slopesMaps'

    # ---------------- Calibración / modos ----------------
    param['nModes']     = 100
    param['stroke']     = 1e-9
    param['pathInput']  = 'data_calibration/'
    return param