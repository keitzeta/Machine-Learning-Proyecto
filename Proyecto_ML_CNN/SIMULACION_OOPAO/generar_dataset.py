import argparse, contextlib, faulthandler, io, os, sys, time
import numpy as np


def _agregar_oopao_al_path():
    try:
        import OOPAO
        return
    except ModuleNotFoundError:
        pass
    carpeta = os.path.dirname(os.path.abspath(__file__))
    while True:
        for raiz in (carpeta, os.path.join(carpeta, 'OOPAO')):
            if os.path.exists(os.path.join(raiz, 'OOPAO', 'Telescope.py')):
                sys.path.insert(0, raiz)
                return
        padre = os.path.dirname(carpeta)
        if padre == carpeta:
            raise SystemExit('No se encontró OOPAO. Agrega a PYTHONPATH la carpeta que contiene la carpeta '
                             'OOPAO con Telescope.py (ver instrucciones).')
        carpeta = padre


_agregar_oopao_al_path()

from OOPAO.Telescope import Telescope
from OOPAO.Source import Source
from OOPAO.Atmosphere import Atmosphere
from OOPAO.DeformableMirror import DeformableMirror
from OOPAO.Pyramid import Pyramid
from parametros_vlt_pywfs import initializeParameterFile
import base_kl_fija


BASE_SEED = {'train': 0, 'val': 100_000_000, 'test': 200_000_000, 'test_ood': 300_000_000}


@contextlib.contextmanager
def quiet():
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            yield
    except BaseException as e:
        sys.stderr.write(f'\n[generar_dataset] Falló dentro de OOPAO ({type(e).__name__}: {e}). '
                         f'Lo último que OOPAO imprimió:\n{buf.getvalue()[-3000:]}\n')
        raise


def construir_sistema(param):
    with quiet():
        tel = Telescope(resolution=param['resolution'], diameter=param['diameter'],
                        samplingTime=param['samplingTime'],
                        centralObstruction=param['centralObstruction'])
        if param['useSpiders']:
            tel.apply_spiders(angle=param['spiderAngle'], thickness_spider=param['spiderThickness'],
                              offset_X=param['spiderOffsetX'], offset_Y=param['spiderOffsetY'])
        ngs = Source(optBand=param['opticalBand'], magnitude=param['magnitude'])
        ngs * tel
        atm = Atmosphere(telescope=tel, r0=param['r0'], L0=param['L0'], windSpeed=param['windSpeed'],
                         fractionalR0=param['fractionnalR0'], windDirection=param['windDirection'],
                         altitude=param['altitude'])
        atm.initializeAtmosphere(tel, compute_covariance=False)
        dm = DeformableMirror(telescope=tel, nSubap=param['nSubaperture'],
                              mechCoupling=param['mechanicalCoupling'])
        tel - atm
        wfs = Pyramid(telescope=tel, nSubap=param['nSubaperture'], modulation=param['modulation'],
                      lightRatio=param['lightThreshold'], n_pix_separation=param['n_pix_separation'],
                      psfCentering=param['psfCentering'], postProcessing=param['postProcessing'])
        wfs.cam.photonNoise = 0
        wfs.cam.readoutNoise = 0
        wfs.cam.backgroundNoise = 0
    return tel, ngs, atm, dm, wfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=list(BASE_SEED), default='train')
    ap.add_argument('--n', type=int, default=None, help='número de muestras (por defecto 50: solo prueba)')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_dataset'))
    ap.add_argument('--base', default=base_kl_fija.DIR_DEFECTO, help='carpeta con la base K-L fija')
    args = ap.parse_args()
    if args.n is None:
        args.n = 50
        print('>>> Sin --n: modo PRUEBA con 50 muestras (no es el dataset real). '
              'Ver instrucciones en la cabecera del archivo.')

    param = initializeParameterFile()
    if args.split == 'test_ood':
        r0_lo, r0_hi = param['r0_ood_min'], param['r0_ood_max']
    else:
        r0_lo, r0_hi = param['r0_min'], param['r0_max']

    print(f'[{args.split}] 1/3 Construyendo el sistema (telescopio, atmósfera, DM, PyWFS)...', flush=True)
    tel, ngs, atm, dm, wfs = construir_sistema(param)
    print(f'[{args.split}] 2/3 Cargando la base K-L fija...', flush=True)
    base = base_kl_fija.cargar(args.base, param, tel, dm)
    B = base['B']
    B_pinv = np.linalg.pinv(B)
    print(f'[{args.split}] 3/3 Generando {args.n} muestras (r0 entre {r0_lo} y {r0_hi} m)...', flush=True)
    pupil = tel.pupil > 0
    nM = param['nModes']

    with quiet():
        ngs * tel
        tel + atm

    rng = np.random.default_rng(BASE_SEED[args.split] + 12345)
    inv_r0 = rng.uniform(1 / r0_hi, 1 / r0_lo, size=args.n)
    r0s = 1 / inv_r0

    with quiet():
        tel * wfs
    frame_shape = wfs.cam.frame.shape
    frames = np.zeros((args.n, *frame_shape), dtype=np.float32)
    coefs = np.zeros((args.n, nM), dtype=np.float32)
    opd_rms = np.zeros(args.n, dtype=np.float32)
    fit_res = np.zeros(args.n, dtype=np.float32)

    t0 = time.time()
    for i in range(args.n):
        with quiet():
            atm.r0 = float(r0s[i])
            atm.generateNewPhaseScreen(seed=BASE_SEED[args.split] + 10 * i)
            tel * wfs
        opd = np.array(tel.OPD[pupil], dtype=np.float64)
        opd -= opd.mean()
        c = B_pinv @ opd
        frames[i] = wfs.cam.frame
        coefs[i] = c * 1e9
        opd_rms[i] = opd.std() * 1e9
        fit_res[i] = (opd - B @ c).std() * 1e9
        if (i + 1) % max(1, args.n // 10) == 0 or i == 0:
            el = time.time() - t0
            print(f'[{args.split}] {i+1}/{args.n}  ({el:.0f} s, ETA {el/(i+1)*(args.n-i-1):.0f} s)', flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f'{args.split}.npz')
    np.savez_compressed(path, frames=frames, coefs_nm=coefs, r0=r0s.astype(np.float32),
                        opd_rms_nm=opd_rms, fit_residual_nm=fit_res,
                        wavelength_m=np.float32(ngs.wavelength), nModes=nM, base_kl_hash=np.array(base['hash']),
                        r0_range=np.array([r0_lo, r0_hi], dtype=np.float32))
    print(f'Guardado {os.path.abspath(path)}: frames {frames.shape}, coefs {coefs.shape}')
    print(f'OPD rms [nm]: min {opd_rms.min():.0f} | mediana {np.median(opd_rms):.0f} | max {opd_rms.max():.0f}')
    print(f'Residuo fuera de los {nM} modos [nm]: mediana {np.median(fit_res):.0f}')


if __name__ == '__main__':
    main()
