export function startScrollMotion() {
  const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
  const study = document.querySelector('.hero-art');
  const targets = [...document.querySelectorAll('[data-scroll-reveal]')];
  const state = { progress: 0, reduced: preference.matches };
  let frame = 0;
  let observer;

  function update() {
    frame = 0;
    if (state.reduced || document.hidden) return;
    const bounds = study.getBoundingClientRect();
    const viewport = window.innerHeight;
    // The illustration moves through shallow depth as it crosses the viewport.
    state.progress = Math.max(-1, Math.min(1,
      (viewport * 0.5 - (bounds.top + bounds.height * 0.5)) / (viewport * 0.5 + bounds.height * 0.5)));
    const strength = window.innerWidth <= 800 ? 0.5 : 1;
    const progress = state.progress * strength;
    study.style.setProperty('--study-rise', `${progress * -32}px`);
    study.style.setProperty('--study-turn', `${progress * 9}deg`);
    study.style.setProperty('--study-tilt', `${progress * -5}deg`);
    study.style.setProperty('--study-depth', `${progress * 24}px`);
  }

  function schedule() {
    if (!state.reduced && !document.hidden && !frame) frame = requestAnimationFrame(update);
  }

  function configure() {
    state.reduced = preference.matches;
    observer?.disconnect();
    cancelAnimationFrame(frame);
    frame = 0;
    targets.forEach((target) => target.classList.remove('motion-reveal', 'is-revealed'));
    document.documentElement.classList.toggle('scroll-motion', !state.reduced);
    if (state.reduced) {
      state.progress = 0;
      ['--study-rise', '--study-turn', '--study-tilt', '--study-depth'].forEach((property) => study.style.removeProperty(property));
      return;
    }
    if ('IntersectionObserver' in window) {
      observer = new IntersectionObserver((entries) => {
        entries.forEach(({ target, isIntersecting }) => {
          if (!isIntersecting) return;
          target.classList.add('is-revealed');
          observer.unobserve(target);
        });
      }, { threshold: 0.08, rootMargin: '0px 0px -32px 0px' });
      targets.forEach((target) => {
        // Leave content at an initial anchor link fully visible.
        if (target.getBoundingClientRect().top < window.innerHeight) return;
        target.classList.add('motion-reveal');
        observer.observe(target);
      });
    }
    schedule();
  }

  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', schedule, { passive: true });
  document.addEventListener('visibilitychange', schedule);
  document.addEventListener('focusin', ({ target }) => {
    const panel = target.closest('.motion-reveal');
    if (!panel) return;
    panel.classList.remove('motion-reveal');
    observer?.unobserve(panel);
  });
  preference.addEventListener('change', configure);
  configure();
  return state;
}
