import argparse, os, time
import numpy as np

import generar_dataset as g
import base_kl_fija
from OOPAO.calibration.InteractionMatrix import InteractionMatrix

SPLITS = ['train', 'val', 'test', 'test_ood']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_dataset'))
    ap.add_argument('--n', type=int, default=None, help='limitar a las primeras n muestras de cada split')
    ap.add_argument('--base', default=base_kl_fija.DIR_DEFECTO, help='carpeta con la base K-L fija')
    ap.add_argument('--splits', nargs='+', default=SPLITS, choices=SPLITS)
    args = ap.parse_args()

    param = g.initializeParameterFile()
    nM = param['nModes']

    print('1/3 Construyendo el sistema...', flush=True)
    tel, ngs, atm, dm, wfs = g.construir_sistema(param)

    print('2/3 Base K-L fija y matriz de interacción...', flush=True)
    base = base_kl_fija.cargar(args.base, param, tel, dm)
    M2C, B = base['M2C'], base['B']
    with g.quiet():
        tel - atm
        calib = InteractionMatrix(ngs=ngs, tel=tel, dm=dm, wfs=wfs, M2C=M2C, stroke=param['stroke'],
                                  atm=atm, nMeasurements=50, noise='off')
    M = np.asarray(calib.M)
    print(f'   IMat {calib.D.shape} | reconstructor {M.shape} | condición {calib.cond:.1f}', flush=True)

    print('3/3 Reconstruyendo cada split...', flush=True)
    datos, preds = {}, {}
    for split in args.splits:
        ruta = os.path.join(args.data, f'{split}.npz')
        if not os.path.exists(ruta):
            print(f'   [{split}] no existe {ruta}, se omite')
            continue
        d = np.load(ruta)
        n = args.n or len(d['frames'])
        frames = d['frames'][:n]
        datos[split] = dict(c=d['coefs_nm'][:n].astype(np.float64), r0=d['r0'][:n], opd=d['opd_rms_nm'][:n])
        t0 = time.time()
        pred = np.zeros((n, nM), dtype=np.float64)
        for i, fr in enumerate(frames):
            with g.quiet():
                _, senal = wfs.signalProcessing(np.asarray(fr, dtype=np.float64))
            pred[i] = (M @ np.asarray(senal, dtype=np.float64).ravel()) * 1e9
        preds[split] = pred
        print(f'   [{split}] {n} frames reconstruidos ({time.time()-t0:.0f} s)', flush=True)

        ruta_g = os.path.join(args.data, 'baseline_lineal_ganancias.npy')
    if 'train' in preds:
        ganancia = np.einsum('nk,nk->k', preds['train'], datos['train']['c']) / np.einsum('nk,nk->k', datos['train']['c'], datos['train']['c'])
        np.save(ruta_g, ganancia)
    elif os.path.exists(ruta_g):
        ganancia = np.load(ruta_g)
    else:
        raise SystemExit('Hace falta el split train (o un baseline_lineal_ganancias.npy existente) para calcular la compensación de ganancia.')
    print(f'   Ganancia óptica estimada: modo 1 = {ganancia[0]:.2f} | modo 3 = {ganancia[2]:.2f} | '
          f'modo 10 = {ganancia[9]:.2f} | modo 50 = {ganancia[49]:.2f} | modo 100 = {ganancia[99]:.2f}')

    def tabla(nombre, pred, dd):
        c, r0, opd = dd['c'], dd['r0'], dd['opd']
        resid = np.std((pred - c) @ B.T, axis=1)
        out = [f'   {nombre}', f'   {"r0 [m]":>11} {"N":>6} {"OPD entrada [nm]":>17} {"residuo [nm]":>13} {"residuo/entrada":>16}']
        edges = np.linspace(r0.min(), r0.max() + 1e-9, 5)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (r0 >= lo) & (r0 < hi)
            if m.sum():
                out.append(f'   {lo:5.2f}-{hi:5.2f} {m.sum():6d} {np.median(opd[m]):17.0f} '
                           f'{np.median(resid[m]):13.0f} {np.median(resid[m]/opd[m]):16.2f}')
        out.append(f'   Todo el split: residuo mediano = {np.median(resid):.0f} nm (OPD de entrada mediano = {np.median(opd):.0f} nm)')
        return out

    lineas = []
    for split, pred in preds.items():
        dd = datos[split]
        pred_g = pred / ganancia
        np.save(os.path.join(args.data, f'baseline_lineal_gain_{split}.npy'), pred_g.astype(np.float32))
        corr = [np.corrcoef(pred_g[:, k], dd['c'][:, k])[0, 1] for k in range(5)]
        aviso = '' if min(corr) > 0 else '   <-- ¡AVISO! correlación negativa: la base K-L no coincide con la del dataset'
        bloque = [f'\n[{split}]  N={len(pred_g)}  corr. modos 1-5: ' + ' '.join(f'{x:.2f}' for x in corr) + aviso]
        bloque += tabla('Lineal + compensación de ganancia óptica (ganancias ajustadas en train)', pred_g, dd)
        lineas += bloque
        print('\n'.join(bloque), flush=True)

    resumen = os.path.join(args.data, 'baseline_lineal_gain_resumen.txt')
    with open(resumen, 'w', encoding='utf-8') as f:
        f.write('Baseline lineal con compensación de ganancia (reconstructor por matriz de interacción) sobre el dataset\n')
        f.write('Residuo = rms del frente de onda residual dentro de los nModes modos K-L (no incluye altos órdenes)\n')
        f.write('\n'.join(lineas) + '\n')
    print(f'\nGuardado {os.path.abspath(resumen)}')


if __name__ == '__main__':
    main()
