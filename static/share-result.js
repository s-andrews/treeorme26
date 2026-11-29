const resultSharing = (() => {
  const actions = document.querySelector('#result-actions');
  const result = document.querySelector('#result');
  const share = document.querySelector('#share-result');
  const download = document.querySelector('#download-result');
  const status = document.querySelector('#share-status');
  const logo = document.querySelector('.brand img');
  const scale = document.querySelector('.score-gauge > img');
  const pointer = document.querySelector('.score-pointer img');
  let file;
  let generation = 0;
  let background;
  let banner;

  function drawCentered(context, image, x, y, width, height, cover = false) {
    const sourceWidth = image.naturalWidth || image.width;
    const sourceHeight = image.naturalHeight || image.height;
    const fit = cover ? Math.max : Math.min;
    const ratio = fit(width / sourceWidth, height / sourceHeight);
    const drawnWidth = sourceWidth * ratio;
    const drawnHeight = sourceHeight * ratio;
    context.drawImage(image, x + (width - drawnWidth) / 2, y + (height - drawnHeight) / 2,
      drawnWidth, drawnHeight);
  }

  function drawGauge(context, x, y, size, score) {
    const units = size / 1254;
    context.drawImage(scale, x, y, size, size);
    context.save();
    context.translate(x + 620 * units, y + 887 * units);
    context.rotate((score - 100) * Math.PI / 100);
    // Match the artwork coordinates and quarter-size pointer used on the page.
    const pointerUnits = units / 4;
    context.drawImage(pointer, -207 * pointerUnits, -377 * pointerUnits,
      pointer.naturalWidth * pointerUnits, pointer.naturalHeight * pointerUnits);
    context.restore();
  }

  function reset() {
    generation += 1;
    file = undefined;
    actions.hidden = true;
    share.hidden = true;
    download.hidden = true;
    download.disabled = true;
    status.textContent = '';
  }

  async function prepare(photo, score, confidence, label) {
    reset();
    const current = generation;
    actions.hidden = false;
    try {
      if (!background) {
        background = new Image();
        background.src = actions.dataset.background;
        banner = new Image();
        banner.src = actions.dataset.banner;
      }
      await Promise.all([logo, scale, pointer, background, banner].map(image => image.decode()));
      if (document.fonts) {
        await Promise.allSettled([
          document.fonts.load('56px "Lilita One"'),
          document.fonts.load('80px "Share Tech Mono"'),
        ]);
      }
      if (current !== generation) return;

      const card = document.createElement('canvas');
      card.width = card.height = 1080;
      const context = card.getContext('2d');
      drawCentered(context, background, 0, 0, 1080, 1080, true);
      drawCentered(context, logo, 64, 45, 952, 144);
      context.drawImage(banner, 0, 205, 1080, 100);
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.fillStyle = '#fff';
      context.font = '80px "Share Tech Mono", monospace';
      context.fillText('TreeOrMe', 540, 255);

      context.fillStyle = '#08082f';
      context.fillRect(48, 330, 472, 472);
      drawCentered(context, photo, 48, 330, 472, 472);
      drawGauge(context, 550, 325, 482, score);

      context.textBaseline = 'alphabetic';
      context.fillStyle = '#ffd42a';
      context.font = '56px "Lilita One", "Trebuchet MS", sans-serif';
      context.fillText(`I'm ${confidence}% confident`, 540, 890, 960);
      context.font = '72px "Lilita One", "Trebuchet MS", sans-serif';
      context.fillText(`this is a ${label}`, 540, 980, 960);

      const blob = await new Promise(resolve => card.toBlob(resolve, 'image/png'));
      if (current !== generation) return;
      if (!blob) throw new Error('Image encoding failed');
      file = new File([blob], 'treeorme-result.png', { type: 'image/png' });
      download.disabled = false;
      share.hidden = !(navigator.share && navigator.canShare?.({ files: [file] }));
    } catch {
      if (current === generation) status.textContent = 'Could not create the result image.';
    }
  }

  result.addEventListener('animationend', event => {
    if (event.target === result && event.animationName === 'reveal-result' && !actions.hidden) {
      download.hidden = false;
    }
  });

  share.addEventListener('click', async () => {
    if (!file) return;
    const current = generation;
    try {
      await navigator.share({ files: [file] });
    } catch (error) {
      if (current === generation && error.name !== 'AbortError') {
        status.textContent = 'Sharing is unavailable. You can still download the image.';
      }
    }
  });

  download.addEventListener('click', () => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const link = document.createElement('a');
    link.href = url;
    link.download = file.name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  return { prepare, reset };
})();
