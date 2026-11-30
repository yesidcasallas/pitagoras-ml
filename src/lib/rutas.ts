export function rutaPublica(ruta: `/${string}`): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  return `${base}${ruta}`;
}

export const rutas = {
  calculadora: rutaPublica('/'),
  modelo: rutaPublica('/modelo/'),
} as const;
