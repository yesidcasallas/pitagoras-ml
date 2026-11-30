import modelo from './modelo.json' with { type: 'json' };

export const lados = ['a', 'b', 'c'];

export function recorrido(lado, medidas) {
  if (!lados.includes(lado)) throw new Error('Selecciona el lado que quieres calcular.');
  const conocidos = lados.filter((clave) => clave !== lado);
  const valores = conocidos.map((clave) => medidas[clave]);
  if (valores.some((valor) => !Number.isFinite(valor) || valor <= 0)) {
    throw new Error('Introduce dos medidas mayores que cero.');
  }
  if (lado !== 'c' && medidas.c <= medidas[conocidos[0]]) {
    throw new Error('La hipotenusa (c) debe ser mayor que el cateto conocido.');
  }

  const mayor = Math.max(...valores);
  const menor = Math.min(...valores);
  const escala = lado === 'c' ? mayor : Math.sqrt(mayor) * Math.sqrt(mayor - menor);
  const entrada = [menor / mayor, ...lados.map((clave) => Number(clave === lado))];

  const capas = [];
  let activaciones = entrada;
  for (const capa of modelo.layers) {
    const sumas = capa.weights.map((pesos, neurona) =>
      pesos.reduce((total, peso, i) => total + peso * activaciones[i], capa.bias[neurona]));
    activaciones = sumas.map((suma) => capa.activation === 'tanh' ? Math.tanh(suma) : suma);
    capas.push({ sumas, activaciones });
  }
  const [factor] = activaciones;

  const estimado = factor * escala;
  if (!Number.isFinite(estimado) || estimado <= 0) {
    throw new Error('Las medidas superan la precisión numérica del modelo para este triángulo.');
  }
  // Evita que el error de aproximación invierta el orden de las longitudes.
  const valor = lado === 'c' ? Math.max(mayor, estimado) : Math.min(mayor, estimado);
  return { entrada, capas, escala, factor, valor };
}

export function predecir(lado, medidas) {
  return recorrido(lado, medidas).valor;
}
