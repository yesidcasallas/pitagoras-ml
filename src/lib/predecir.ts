import modelo from './modelo.json' with { type: 'json' };

export const lados = ['a', 'b', 'c'] as const;
export type Lado = typeof lados[number];
export type Medidas = Partial<Record<Lado, number | null>>;

interface CapaCalculada {
  sumas: number[];
  activaciones: number[];
}

export interface Recorrido {
  entrada: number[];
  capas: CapaCalculada[];
  escala: number;
  factor: number;
  valor: number;
}

interface Capa {
  activation: string;
  weights: number[][];
  bias: number[];
  gates?: number[][];
}

export function evaluarCapas(entrada: number[], red: Capa[]): CapaCalculada[] {
  let activaciones = entrada;
  return red.map((capa) => {
    const sumas = capa.weights.map((pesos, neurona) =>
      pesos.reduce((total, peso, i) => total + peso * activaciones[i], capa.bias[neurona]));
    activaciones = sumas.map((suma, i) => {
      if (capa.activation === 'tanh') return Math.tanh(suma);
      if (capa.activation === 'relu') return Math.max(0, suma);
      if (capa.activation === 'relu_gate' && capa.gates) {
        const indicador = capa.gates[i].reduce((total, indice) => total + activaciones[indice], 0);
        return indicador === 0 ? 0 : Math.max(0, suma) * indicador;
      }
      return suma;
    });
    return { sumas, activaciones };
  });
}

export function esLado(valor: unknown): valor is Lado {
  return lados.some((lado) => lado === valor);
}

export function recorrido(lado: Lado, medidas: Medidas): Recorrido {
  if (!esLado(lado)) throw new Error('Selecciona el lado que quieres calcular.');
  const conocidos = lados.filter((clave) => clave !== lado);
  const valores = conocidos.map((clave) => medidas[clave]);
  if (!valores.every((valor): valor is number => typeof valor === 'number' && Number.isFinite(valor) && valor > 0)) {
    throw new Error('Introduce dos medidas mayores que cero.');
  }
  // Para los catetos, c es la segunda de las dos medidas conocidas.
  if (lado !== 'c' && valores[1] <= valores[0]) {
    throw new Error('La hipotenusa (c) debe ser mayor que el cateto conocido.');
  }

  const mayor = Math.max(...valores);
  const menor = Math.min(...valores);
  const escala = lado === 'c' ? mayor : Math.sqrt(mayor) * Math.sqrt(mayor - menor);
  const entrada = [menor / mayor, ...lados.map((clave) => Number(clave === lado))];

  const capas = evaluarCapas(entrada, modelo.layers);
  const [factor] = capas[capas.length - 1].activaciones;

  const estimado = factor * escala;
  if (!Number.isFinite(estimado) || estimado <= 0) {
    throw new Error('Las medidas superan la precisión numérica del modelo para este triángulo.');
  }
  // Evita que el error de aproximación invierta el orden de las longitudes.
  const valor = lado === 'c' ? Math.max(mayor, estimado) : Math.min(mayor, estimado);
  return { entrada, capas, escala, factor, valor };
}

export function predecir(lado: Lado, medidas: Medidas): number {
  return recorrido(lado, medidas).valor;
}
