"""Entrena una red de dos entradas y una salida para estimar la hipotenusa."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parents[1]


def datos(filas, split):
    filas = [f for f in filas if f['split'] == split and f['salida']['lado'] == 'c']
    return np.array([[f['entrada']['a'], f['entrada']['b']] for f in filas]), np.array([f['salida']['valor'] for f in filas])


def main():
    with ZipFile(RAIZ / 'pitagoras_ml.zip') as archivo:
        filas = json.loads(archivo.read('pitagoras_ml/dataset.json'))['examples']
    x, y = datos(filas, 'train')
    x_test, y_test = datos(filas, 'test')

    # Las capas sin sesgos y la activación ReLU conservan el cambio de escala:
    # si ambos catetos se duplican, la salida también. No se normaliza al predecir.
    angulos = np.linspace(0, np.pi / 2, 8)[1:-1]
    inicial = np.vstack((np.eye(2), np.column_stack((-np.sin(angulos), np.cos(angulos)))))
    n = inicial.shape[0]

    def predecir(parametros, entradas):
        return np.maximum(entradas @ parametros[:2*n].reshape(n, 2).T, 0) @ parametros[2*n:]

    with threadpool_limits(limits=1):
        # Ponderamos el error por la longitud real para que los triángulos
        # pequeños también influyan en el ajuste de ambos conjuntos de pesos.
        salida_inicial = np.linalg.lstsq(np.maximum(x @ inicial.T, 0) / y[:, None], np.ones_like(y), rcond=None)[0]
        resultado = least_squares(lambda p: (predecir(p, x) - y) / y,
                                  np.r_[inicial.ravel(), salida_inicial], max_nfev=200)
    parametros = resultado.x
    error = predecir(parametros, x_test) - y_test
    modelo = {
        'input_size': 2,
        'layers': [
            {'activation': 'relu', 'weights': parametros[:2*n].reshape(n, 2).tolist(), 'bias': [0] * n},
            {'activation': 'identity', 'weights': [parametros[2*n:].tolist()], 'bias': [0]},
        ],
        'training': {'train_examples': len(y), 'test_examples': len(y_test),
                     'test_mape': float(np.mean(np.abs(error) / y_test) * 100)},
    }
    (RAIZ / 'src/lib/modelo-directo.json').write_text(json.dumps(modelo, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f"MAPE: {modelo['training']['test_mape']:.4f}%")


if __name__ == '__main__':
    main()
