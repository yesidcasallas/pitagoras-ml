"""Entrena el perceptrón multicapa con la partición original del ZIP."""

import json
from math import sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits


RAIZ = Path(__file__).resolve().parents[1]
LADOS = ('a', 'b', 'c')
SEMILLA = 42
CAPAS_OCULTAS = (16, 8)


def codificar(fila):
    lado = fila['salida']['lado']
    menor, mayor = sorted(valor for valor in fila['entrada'].values() if valor is not None)
    # La escala conserva las unidades. Para los catetos, la raíz de la
    # diferencia relativa estabiliza la salida cerca de triángulos degenerados.
    escala = mayor if lado == 'c' else sqrt(mayor) * sqrt(mayor - menor)
    entradas = [menor / mayor, *(float(lado == opcion) for opcion in LADOS)]
    return entradas, escala, fila['salida']['valor']


def medidas(real, estimado):
    error = np.abs(estimado - real)
    return {
        'n': len(real),
        'mae': float(error.mean()),
        'rmse': float(np.sqrt(np.mean(error**2))),
        'mape': float(np.mean(error / real) * 100),
    }


def main():
    with ZipFile(RAIZ / 'pitagoras_ml.zip') as archivo:
        ejemplos = json.loads(archivo.read('pitagoras_ml/dataset.json'))['examples']

    train = [fila for fila in ejemplos if fila['split'] == 'train']
    test = [fila for fila in ejemplos if fila['split'] == 'test']
    ids_train = {fila['triangle_id'] for fila in train}
    ids_test = {fila['triangle_id'] for fila in test}
    assert not ids_train.intersection(ids_test)
    x_train, escalas_train, real_train = zip(*(codificar(fila) for fila in train))
    x_test, escalas_test, real_test = zip(*(codificar(fila) for fila in test))
    real_test = np.array(real_test)
    factores = np.divide(real_train, escalas_train)
    media, desvio = factores.mean(), factores.std()
    red = MLPRegressor(hidden_layer_sizes=CAPAS_OCULTAS, activation='tanh', solver='lbfgs',
                       alpha=1e-8, tol=1e-12, max_iter=4000, max_fun=6000, random_state=SEMILLA)
    with threadpool_limits(limits=1):
        red.fit(x_train, (factores - media) / desvio)
        estimado = (red.predict(x_test) * desvio + media) * escalas_test
    por_lado = np.array([fila['salida']['lado'] for fila in test])
    mayores = np.array([max(valor for valor in fila['entrada'].values() if valor is not None) for fila in test])
    estimado = np.where(por_lado == 'c', np.maximum(estimado, mayores), np.minimum(estimado, mayores))
    metricas = {'total': medidas(real_test, estimado)}
    for lado in LADOS:
        filtro = por_lado == lado
        metricas[lado] = medidas(real_test[filtro], estimado[filtro])

    capas = [
        {'activation': red.activation if i < len(CAPAS_OCULTAS) else red.out_activation_,
         'weights': pesos.T.tolist(), 'bias': sesgos.tolist()}
        for i, (pesos, sesgos) in enumerate(zip(red.coefs_, red.intercepts_))
    ]
    # Integra la desestandarización en la capa de salida lineal exportada.
    capas[-1]['weights'] = (red.coefs_[-1].T * desvio).tolist()
    capas[-1]['bias'] = (red.intercepts_[-1] * desvio + media).tolist()
    modelo = {
        'version': 2,
        'type': 'MLPRegressor',
        'input_size': red.n_features_in_,
        'parameter_count': sum(p.size + s.size for p, s in zip(red.coefs_, red.intercepts_)),
        'layers': capas,
        'training': {
            'seed': SEMILLA, 'optimizer': red.solver, 'iterations': red.n_iter_,
            'train_triangles': len(ids_train), 'test_triangles': len(ids_test),
            'train_examples': len(train), 'test_examples': len(test),
            'synthetic_cathetus_range': [0.1, 1000.0], 'test_metrics': metricas,
            'example': train[0],
        },
    }
    ruta = RAIZ / 'src/lib/modelo.json'
    ruta.write_text(json.dumps(modelo, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(metricas, indent=2))


if __name__ == '__main__':
    main()
