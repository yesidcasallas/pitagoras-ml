import type { APIRoute } from 'astro';
import { rutas } from '../lib/rutas.ts';

export const GET: APIRoute = ({ site }) => {
  const urls = site ? Object.values(rutas).map((ruta) => `  <url><loc>${new URL(ruta, site).href}</loc></url>`) : [];
  return new Response([
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...urls,
    '</urlset>',
  ].join('\n'), { headers: { 'Content-Type': 'application/xml; charset=utf-8' } });
};
