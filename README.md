# Pitágoras ML

Calculadora de triángulos rectángulos hecha con Astro. Ingresa dos medidas para estimar el lado faltante con una red neuronal y ver cómo se propagan los valores por sus capas.

## Empezar

Necesitas Node.js 22.23.4 o posterior y pnpm.

```bash
pnpm install
pnpm dev
```

Abre [http://localhost:4321](http://localhost:4321). En `/modelo` puedes ver los datos de entrenamiento, la arquitectura y las métricas de la red.

## Publicar en GitHub Pages

En el repositorio, selecciona **Settings → Pages → Source → GitHub Actions**. El workflow publica `dist/` al subir cambios a `main`. También puedes iniciarlo desde la pestaña **Actions**.
