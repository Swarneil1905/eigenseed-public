'use strict';

const byId = id => document.getElementById(id);
const slider = byId('marked');
const percent = fraction => Number((100 * fraction).toFixed(1)) + '%';

function updateLoss() {
  const m = Number(slider.value);
  const n = Number(slider.max);
  const p = m / n;
  const weighted = 2 * p / (1 + p);
  byId('howmany').textContent = m + ' / ' + n;
  byId('uniform').style.width = p * 100 + '%';
  byId('weighted').style.width = weighted * 100 + '%';
  byId('uval').textContent = percent(p);
  byId('wval').textContent = percent(weighted);
  const high = (2 / (1 + p)).toFixed(2);
  const low = (1 / (1 + p)).toFixed(2);
  const exact = m * Math.round(100 * high) + (n - m) * Math.round(100 * low) === 100 * n;
  byId('math').textContent = m + ' × ' + high + ' + ' + (n - m) + ' × ' + low + (exact ? ' = ' : ' ≈ ') + n;
}
slider.disabled = false;
slider.addEventListener('input', updateLoss);
updateLoss();

const filters = document.querySelector('.filters');
const buttons = filters.querySelectorAll('button');
buttons.forEach((button, index) => {
  button.addEventListener('click', () => {
    const n = index === 0 ? 144 : 48;
    buttons.forEach(b => b.setAttribute('aria-pressed', b === button ? 'true' : 'false'));
    byId('panelN').textContent = n + ' stories';
    document.querySelectorAll('.bar').forEach(row => {
      const count = Number(row.dataset.values.split(' ')[index]);
      const rate = 100 * count / n;
      row.querySelector('i').style.width = rate + '%';
      row.querySelector('b').textContent = count + ' / ' + n;
      row.querySelector('strong').textContent = rate.toFixed(1) + '%';
    });
  });
});
filters.hidden = false;

document.querySelectorAll('.code button').forEach(button => {
  if (!navigator.clipboard) return;
  button.hidden = false;
  button.addEventListener('click', async () => {
    const code = button.parentElement.querySelector('code');
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected';
    }
    setTimeout(() => { button.textContent = 'Copy'; }, 1800);
  });
});

const links = Array.from(document.querySelectorAll('aside a'));
const sections = links.map(a => document.querySelector(a.hash));
let active = 0;
function readingPosition() {
  const max = Math.max(1, document.documentElement.scrollHeight - innerHeight);
  byId('progress').style.transform = 'scaleX(' + Math.min(1, Math.max(0, scrollY / max)) + ')';
  let next = 0;
  sections.forEach((section, i) => {
    if (section.getBoundingClientRect().top <= 152 || scrollY >= max - 2) next = i;
  });
  if (next !== active) {
    links[active].removeAttribute('aria-current');
    links[next].setAttribute('aria-current', 'location');
    active = next;
  }
}
window.addEventListener('scroll', readingPosition, {passive: true});
window.addEventListener('resize', readingPosition);
readingPosition();
