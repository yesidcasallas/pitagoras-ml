"""Entrena y compara la red directa de cinco entradas con las redes originales."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parents[1]


def datos(filas, split):
    filas = [f for f in filas if f['split'] == split and f['salida']['lado'] == 'c']
    return np.array([[f['entrada']['a'], f['entrada']['b']] for f in filas]), np.array([f['salida']['valor'] for f in filas])


def entrenar_cateto(filas, cantidad=22, puntos_finales=(.45, .65, .85, 1)):
    def conjunto(split):
        ejemplos = [f for f in filas if f['split'] == split and f['salida']['lado'] in ('a', 'b')]
        return (np.array([[f['entrada']['b' if f['salida']['lado'] == 'a' else 'a'], f['entrada']['c']] for f in ejemplos]),
                np.array([f['salida']['valor'] for f in ejemplos]))

    x, y = conjunto('train')
    x_test, y_test = conjunto('test')
    # Ajustar una interpolación lineal en una base estable durante el entrenamiento.
    # En el navegador se evalúa la misma función con dos entradas crudas y ReLU.
    diferencias = (x[:, 1] - x[:, 0]) / x[:, 1]
    puntos = np.r_[0, np.geomspace(diferencias.min(), .3, cantidad), puntos_finales]
    base = np.array([np.interp(diferencias, puntos, columna) for columna in np.eye(len(puntos))[1:]]).T
    with threadpool_limits(limits=1):
        ajuste = lsq_linear(base * (x[:, 1] / y)[:, None], np.ones_like(y), bounds=(0, 1))
    pendientes = np.diff(np.r_[0, ajuste.x]) / np.diff(puntos)
    pesos = np.column_stack((-np.ones(len(pendientes)), 1 - puntos[:-1]))
    salida = np.diff(np.r_[0, pendientes])
    prediccion = np.maximum(x_test @ pesos.T, 0) @ salida
    modelo = {
        'input_size': 2,
        'layers': [
            {'activation': 'relu', 'weights': pesos.tolist(), 'bias': [0] * len(pesos)},
            {'activation': 'identity', 'weights': [salida.tolist()], 'bias': [0]},
        ],
        'training': {'train_examples': len(x), 'test_examples': len(x_test),
                     'test_mape': float(np.mean(np.abs(prediccion - y_test) / y_test) * 100)},
    }
    return modelo


def entrenar_hipotenusa(filas, cantidad=8):
    x, y = datos(filas, 'train')
    x_test, y_test = datos(filas, 'test')

    # Las capas sin sesgos y la activación ReLU conservan el cambio de escala:
    # si ambos catetos se duplican, la salida también. No se normaliza al predecir.
    angulos = np.linspace(0, np.pi / 2, cantidad)[1:-1]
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
    return modelo


def combinar(hipotenusa, cateto):
    def parametros(modelo):
        return (modelo['layers'][0]['weights'], modelo['layers'][1]['weights'][0])

    pesos_c, salida_c = parametros(hipotenusa)
    pesos_ab, salida_ab = parametros(cateto)
    nc, nab = len(pesos_c), len(pesos_ab)
    # Las últimas tres neuronas de la primera capa conservan los indicadores.
    # La segunda calcula las estimaciones parciales y activa solo la del lado pedido.
    primera = [p + [0, 0, 0] for p in pesos_c + pesos_ab]
    primera += [[0, 0, *fila] for fila in np.eye(3, dtype=int).tolist()]
    return {
        'input_size': 5,
        'layers': [
            {'activation': 'relu', 'weights': primera, 'bias': [0] * len(primera)},
            {'activation': 'relu_gate', 'weights': [salida_c + [0] * (nab + 3),
                                                    [0] * nc + salida_ab + [0] * 3],
             'bias': [0, 0], 'gates': [[nc + nab + 2], [nc + nab, nc + nab + 1]]},
            {'activation': 'identity', 'weights': [[1, 1]], 'bias': [0]},
        ],
    }


def evaluar(modelo, filas):
    lados = ('a', 'b', 'c')
    errores = {lado: [] for lado in (*lados, 'total')}
    for fila in filas:
        if fila['split'] != 'test':
            continue
        lado = fila['salida']['lado']
        entrada = [fila['entrada'][clave] for clave in lados if clave != lado]
        activaciones = np.array(entrada + [int(clave == lado) for clave in lados])
        for capa in modelo['layers']:
            suma = np.array(capa['weights']) @ activaciones + capa['bias']
            if capa['activation'] == 'relu_gate':
                suma = np.maximum(suma, 0) * [sum(activaciones[i] for i in grupo) for grupo in capa['gates']]
            activaciones = np.maximum(suma, 0) if capa['activation'] == 'relu' else suma
        real = fila['salida']['valor']
        error = abs(activaciones[0] - real) / real * 100
        errores[lado].append(error)
        errores['total'].append(error)
    return {lado: float(np.mean(valores)) for lado, valores in errores.items()}


def main():
    with ZipFile(RAIZ / 'pitagoras_ml.zip') as archivo:
        filas = json.loads(archivo.read('pitagoras_ml/dataset.json'))['examples']

    anterior = combinar(entrenar_hipotenusa(filas), entrenar_cateto(filas))
    nuevo = combinar(entrenar_hipotenusa(filas, 16),
                     entrenar_cateto(filas, 32, (.39, .48, .57, .66, .75, .84, .92, 1)))
    nuevo['training'] = {
        'train_examples': sum(f['split'] == 'train' for f in filas),
        'test_examples': sum(f['split'] == 'test' for f in filas),
        'test_mape': evaluar(nuevo, filas),
        'baseline_mape': evaluar(anterior, filas),
    }
    (RAIZ / 'src/lib/modelo-directo-unificado.json').write_text(json.dumps(nuevo, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(nuevo['training'], indent=2))


if __name__ == '__main__':
    main()
