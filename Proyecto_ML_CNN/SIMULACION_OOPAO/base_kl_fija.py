import argparse, hashlib, json, os, sys
import numpy as np

DIR_DEFECTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_dataset')
F_M2C, F_B, F_META = 'base_kl_M2C.npy', 'base_kl_B_pupila.npy', 'base_kl_meta.json'
CAMPOS_PARAM = ['nModes', 'resolution', 'diameter', 'centralObstruction', 'nSubaperture', 'mechanicalCoupling',
                'useSpiders', 'spiderAngle', 'spiderThickness', 'spiderOffsetX', 'spiderOffsetY']


def convencion_de_signo(M2C):
    r = np.random.default_rng(2026).standard_normal(M2C.shape[0])
    s = np.sign(M2C.T @ r)
    s[s == 0] = 1.0
    return s


def huella(M2C):
    return hashlib.sha256(np.ascontiguousarray(M2C, dtype=np.float64).tobytes()).hexdigest()[:16]


def crear(directorio=DIR_DEFECTO, forzar=False, m2c_externo=None):
    if os.path.exists(os.path.join(directorio, F_M2C)) and not forzar:
        raise SystemExit(f'Ya existe una base en {directorio}. Para no invalidar los datasets no se sobrescribe. '
                         f'Usa --forzar solo si de verdad quieres regenerar todo.')
    import generar_dataset as g
    param = g.initializeParameterFile()
    nM = param['nModes']
    print('Construyendo el sistema...', flush=True)
    tel, ngs, atm, dm, wfs = g.construir_sistema(param)
    if m2c_externo:
        M2C = np.load(m2c_externo)
        if M2C.shape != (int(dm.nValidAct), nM):
            raise SystemExit(f'El M2C externo tiene forma {M2C.shape}, se esperaba {(int(dm.nValidAct), nM)}.')
        origen = f'externo: {os.path.basename(m2c_externo)}'
        print(f'Usando el M2C externo {m2c_externo}', flush=True)
    else:
        from OOPAO.calibration.compute_KL_modal_basis import compute_M2C
        print('Calculando la base K-L (una sola vez)...', flush=True)
        with g.quiet():
            M2C = compute_M2C(telescope=tel, atmosphere=atm, deformableMirror=dm, param=param,
                              remove_piston=True, display=False)[:, :nM]
        origen = 'compute_M2C local'
    M2C = np.asarray(M2C, dtype=np.float64) * convencion_de_signo(M2C)
    with g.quiet():
        tel - atm
        ngs ** tel
        dm.coefs = M2C
        tel * dm
        B = np.array(tel.OPD[tel.pupil > 0, :], dtype=np.float64)
        dm.coefs = 0
        ngs ** tel
    B -= B.mean(axis=0, keepdims=True)
    G = B.T @ B / B.shape[0]
    desv = float(max(np.abs(np.diag(G) - 1).max(), np.abs(G - np.diag(np.diag(G))).max()))
    print(f'Ortonormalidad de la base sobre este DM: desviación máxima respecto a la identidad = {desv:.1e}')
    if desv > 0.05:
        raise SystemExit('La base NO es ortonormal sobre el DM de este sistema (el M2C no corresponde a este DM). '
                         'No se guarda nada.')

    os.makedirs(directorio, exist_ok=True)
    np.save(os.path.join(directorio, F_M2C), M2C)
    np.save(os.path.join(directorio, F_B), B)
    meta = {k: param[k] for k in CAMPOS_PARAM}
    meta.update(origen=origen, ortonormalidad_desv=desv, pixelArea=int(tel.pixelArea), nValidAct=int(dm.nValidAct), hash=huella(M2C),
                numpy=np.__version__, convencion_signo='signo de M2C[:,k] @ N(0,1) con semilla 2026')
    with open(os.path.join(directorio, F_META), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'Base guardada en {os.path.abspath(directorio)}: M2C {M2C.shape}, B {B.shape}, huella {meta["hash"]}')
    return M2C, B


def cargar(directorio=DIR_DEFECTO, param=None, tel=None, dm=None):
    ruta = {k: os.path.join(directorio, k) for k in (F_M2C, F_B, F_META)}
    if not all(os.path.exists(r) for r in ruta.values()):
        raise SystemExit(f'No se encontró la base K-L fija en {directorio}.\n'
                         f'Créala una sola vez con:  python base_kl_fija.py')
    M2C, B = np.load(ruta[F_M2C]), np.load(ruta[F_B])
    with open(ruta[F_META], encoding='utf-8') as f:
        meta = json.load(f)
    if huella(M2C) != meta['hash']:
        raise SystemExit('base_kl_M2C.npy no coincide con su huella en base_kl_meta.json (archivo alterado).')
    dif = []
    if param is not None:
        dif += [k for k in CAMPOS_PARAM if param[k] != meta[k]]
    if tel is not None and int(tel.pixelArea) != meta['pixelArea']:
        dif.append('pixelArea')
    if dm is not None and int(dm.nValidAct) != meta['nValidAct']:
        dif.append('nValidAct')
    if dif:
        raise SystemExit(f'La base guardada fue creada con otros parámetros del sistema ({", ".join(dif)}). '
                         f'Si cambiaste el sistema a propósito, recrea la base y regenera los datasets.')
    return dict(M2C=M2C, B=B, hash=meta['hash'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=DIR_DEFECTO)
    ap.add_argument('--forzar', action='store_true')
    ap.add_argument('--m2c_externo', default=None, help='archivo .npy con un M2C (n_actuadores, nModes) calculado en otra máquina')
    a = ap.parse_args()
    crear(a.dir, a.forzar, a.m2c_externo)
