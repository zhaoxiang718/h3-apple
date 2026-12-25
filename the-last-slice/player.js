(() => {
  const buttons = [...document.querySelectorAll('[data-source]')];
  const player = document.querySelector('video');
  const controls = document.querySelector('.switch');
  const announce = document.getElementById('now');
  if (!buttons.length || !player) return;
  const stage = document.querySelector('.stage');
  const bar = stage.querySelector('.bar');
  const start = stage.querySelector('.playfilm');
  const toggle = bar.querySelector('.toggle');
  const audio = bar.querySelector('.audio');
  const cc = bar.querySelector('.cc');
  const expand = bar.querySelector('.expand');
  const seek = bar.querySelector('input');
  const [elapsed, length] = bar.querySelectorAll('time');
  const soundIcon = audio.querySelector('path').getAttribute('d');
  const playIcon = toggle.querySelector('path').getAttribute('d');
  let clean = false;
  let captionPref = false;
  const clock = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2,'0');
  function refresh() {
    const paused = player.paused || player.ended;
    const duration = player.duration || (clean ? 15 : 18.75);
    start.hidden = !paused || (player.currentTime > 0 && !player.ended);
    toggle.setAttribute('aria-label', paused ? 'Play' : 'Pause');
    toggle.querySelector('path').setAttribute('d', paused ? playIcon : 'M5 3h5v18H5zm9 0h5v18h-5z');
    audio.setAttribute('aria-label', player.muted ? 'Unmute' : 'Mute');
    audio.querySelector('path').setAttribute('d', player.muted ? 'M2 8h4l6-5v18l-6-5H2zm12.5 1L16 7.5l2.5 3 2.5-3 1.5 1.5-2.5 3 2.5 3-1.5 1.5-2.5-3-2.5 3-1.5-1.5 2.5-3z' : soundIcon);
    elapsed.textContent = clock(player.ended ? Math.round(duration) : player.currentTime);
    length.textContent = clock(Math.round(duration));
    seek.max = duration;
    seek.value = player.currentTime;
    seek.setAttribute('aria-valuetext', elapsed.textContent + ' of ' + length.textContent);
    cc.hidden = !clean || !player.textTracks[0];
    cc.setAttribute('aria-pressed', String(player.textTracks[0]?.mode === 'showing'));
    expand.setAttribute('aria-label', document.fullscreenElement ? 'Exit full screen' : 'Full screen');
  }
  function playPause() {
    if (player.paused || player.ended) player.play().catch(() => { player.controls = true; });
    else player.pause();
  }
  toggle.addEventListener('click', playPause);
  player.addEventListener('click', playPause);
  start.addEventListener('click', () => { toggle.focus({ preventScroll: true }); playPause(); });
  audio.addEventListener('click', () => { player.muted = !player.muted; });
  seek.addEventListener('input', () => { player.currentTime = Number(seek.value); });
  cc.addEventListener('click', () => {
    captionPref = player.textTracks[0].mode !== 'showing';
    player.textTracks[0].mode = captionPref ? 'showing' : 'disabled';
    refresh();
  });
  if (!stage.requestFullscreen && !player.webkitEnterFullscreen) expand.hidden = true;
  expand.addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (stage.requestFullscreen) stage.requestFullscreen().catch(() => player.webkitEnterFullscreen?.());
    else player.webkitEnterFullscreen?.();
  });
  document.addEventListener('fullscreenchange', refresh);
  for (const e of ['timeupdate','loadedmetadata','play','pause','volumechange','ended','seeked'])
    player.addEventListener(e,refresh);
  buttons.forEach((el) => el.addEventListener('click', () => {
    if (el.getAttribute('aria-pressed') === 'true') return;
    const resume = !player.paused && !player.ended;
    const when = player.ended || player.currentTime >= 15 ? 0 : player.currentTime;
    if (clean) captionPref = player.textTracks[0]?.mode === 'showing';
    clean = Boolean(el.dataset.clean);
    player.pause();
    player.poster = el.dataset.poster;
    player.src = el.dataset.source;
    player.setAttribute('aria-label', el.dataset.label);
    player.onloadedmetadata = () => {
      if (when > 0 && when < player.duration) player.currentTime = when;
      if (player.textTracks[0]) player.textTracks[0].mode = clean && captionPref ? 'showing' : 'disabled';
      refresh();
    };
    buttons.forEach((btn) => btn.setAttribute('aria-pressed', String(btn === el)));
    announce.textContent = el.dataset.label;
    player.load();
    if (resume) player.play().catch(() => { player.controls = true; });
  }));
  refresh();
  controls.hidden = false;
  bar.hidden = false;
  player.controls = false;
})();
