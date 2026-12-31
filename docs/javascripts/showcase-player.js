(() => {
  'use strict';

  let lastTrigger = null;
  let globalEscapeBound = false;

  function getLightbox() {
    return document.getElementById('i4j-lightbox');
  }

  function closeLightbox() {
    const lightbox = getLightbox();
    if (!lightbox || lightbox.hidden) return;
    lightbox.hidden = true;
    document.body.style.overflow = '';
    if (lastTrigger && typeof lastTrigger.focus === 'function') {
      lastTrigger.focus();
    }
    lastTrigger = null;
  }

  function bindLightboxOnce() {
    const lightbox = getLightbox();
    if (lightbox && lightbox.dataset.i4jInit !== 'true') {
      lightbox.dataset.i4jInit = 'true';
      const closeBtn = lightbox.querySelector('.i4j-lightbox__close');
      if (closeBtn) closeBtn.addEventListener('click', closeLightbox);
      lightbox.addEventListener('click', ev => {
        if (ev.target === lightbox) closeLightbox();
      });
    }
    if (!globalEscapeBound) {
      globalEscapeBound = true;
      document.addEventListener('keydown', ev => {
        if (ev.key === 'Escape') closeLightbox();
      });
    }
  }

  function initShowcasePlayer(root) {
    if (root.dataset.i4jInit === 'true') return;
    root.dataset.i4jInit = 'true';

    const tabs = Array.from(root.querySelectorAll('[data-i4j-tab]'));
    const panels = Array.from(root.querySelectorAll('[data-i4j-panel]'));
    bindLightboxOnce();

    function activateTab(tabKey, focusTab = false) {
      tabs.forEach(tab => {
        const active = tab.dataset.i4jTab === tabKey;
        tab.setAttribute('aria-selected', String(active));
        tab.classList.toggle('is-active', active);
        tab.tabIndex = active ? 0 : -1;
        if (active && focusTab) tab.focus();
      });
      panels.forEach(panel => {
        const active = panel.dataset.i4jPanel === tabKey;
        panel.hidden = !active;
        panel.classList.toggle('is-active', active);
      });
    }

    tabs.forEach(tab => {
      tab.addEventListener('click', () => activateTab(tab.dataset.i4jTab));
    });

    panels.forEach(panel => {
      const slides = Array.from(panel.querySelectorAll('[data-i4j-slide]'));
      const pills = Array.from(panel.querySelectorAll('[data-i4j-dot]'));
      const prevBtn = panel.querySelector('[data-i4j-prev]');
      const nextBtn = panel.querySelector('[data-i4j-next]');
      const counter = panel.querySelector('[data-i4j-counter]');
      let index = 0;

      function showSlide(nextIndex) {
        if (!slides.length) return;
        index = (nextIndex + slides.length) % slides.length;
        slides.forEach((slide, i) => {
          const active = i === index;
          slide.hidden = !active;
          slide.classList.toggle('is-active', active);
        });
        pills.forEach((pill, i) => {
          const active = i === index;
          pill.classList.toggle('is-active', active);
          pill.setAttribute('aria-current', active ? 'true' : 'false');
        });
        if (counter) {
          counter.textContent = `${index + 1} / ${slides.length}`;
        }
      }

      pills.forEach((pill, i) => {
        pill.addEventListener('click', () => showSlide(i));
      });
      if (prevBtn) prevBtn.addEventListener('click', () => showSlide(index - 1));
      if (nextBtn) nextBtn.addEventListener('click', () => showSlide(index + 1));

      panel._i4jStep = delta => showSlide(index + delta);
      showSlide(0);
    });

    root.addEventListener('keydown', ev => {
      if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
      if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
      const target = ev.target;
      if (target && target.closest && target.closest('input, textarea, select, [contenteditable]')) {
        return;
      }

      const delta = ev.key === 'ArrowRight' ? 1 : -1;
      if (target && target.closest && target.closest('[role="tablist"]') && tabs.length) {
        const currentIdx = tabs.findIndex(t => t.classList.contains('is-active'));
        const nextIdx = (Math.max(0, currentIdx) + delta + tabs.length) % tabs.length;
        ev.preventDefault();
        activateTab(tabs[nextIdx].dataset.i4jTab, true);
        return;
      }

      const activePanel = panels.find(p => !p.hidden);
      if (!activePanel || !activePanel._i4jStep) return;
      ev.preventDefault();
      activePanel._i4jStep(delta);
    });

    root.querySelectorAll('.i4j-slide__img-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const lightbox = getLightbox();
        const lightboxImg = lightbox ? lightbox.querySelector('img') : null;
        const img = btn.querySelector('img');
        if (!lightbox || !lightboxImg || !img) return;
        const lightboxCaption = lightbox.querySelector('.i4j-lightbox__caption');
        const closeBtn = lightbox.querySelector('.i4j-lightbox__close');
        lastTrigger = btn;
        lightboxImg.src = img.currentSrc || img.src;
        lightboxImg.alt = img.alt || '';
        if (lightboxCaption) {
          lightboxCaption.textContent = btn.dataset.caption || img.alt || '';
        }
        lightbox.hidden = false;
        document.body.style.overflow = 'hidden';
        if (closeBtn) closeBtn.focus();
      });
    });

    const initialTab = tabs[0] ? tabs[0].dataset.i4jTab : null;
    if (initialTab) activateTab(initialTab);
  }

  function boot() {
    document.querySelectorAll('[data-i4j-player]').forEach(initShowcasePlayer);
  }

  if (typeof window.document$ !== 'undefined' && window.document$.subscribe) {
    window.document$.subscribe(boot);
  } else if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
