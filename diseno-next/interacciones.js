const copiar = document.querySelector('#copiar');
const comando = document.querySelector('#comando');
const estado = document.querySelector('#estado');

if (navigator.clipboard?.writeText) {
  copiar.closest('.copy-controls').hidden = false;
  copiar.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(comando.textContent);
      estado.textContent = 'Comando copiado.';
    } catch {
      estado.textContent = 'No se pudo copiar automáticamente. Puedes seleccionar el comando y copiarlo.';
    }
  });
}
