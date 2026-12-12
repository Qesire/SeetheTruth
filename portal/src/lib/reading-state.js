const key = 'SeetheTruthPortalReadingV1';
const change = 'portal-reading-change';

export function readingState() {
  try {
    const state = JSON.parse(localStorage.getItem(key));
    return {
      recent: Array.isArray(state?.recent) ? state.recent : [],
      concepts: state?.concepts && typeof state.concepts === 'object' ? state.concepts : {},
    };
  } catch {
    return { recent: [], concepts: {} };
  }
}

function update(edit) {
  try {
    const state = readingState();
    edit(state);
    localStorage.setItem(key, JSON.stringify(state));
    window.dispatchEvent(new Event(change));
    return true;
  } catch {
    return false;
  }
}

export function recordReading(id) {
  return update(state => {
    state.recent = [id, ...state.recent.filter(existing => existing !== id)].slice(0, 12);
  });
}

export function recordConcept(id, mastered) {
  return update(state => {
    const previous = state.concepts[id];
    const isMastered = mastered ?? (previous === 'mastered');
    state.concepts[id] = isMastered ? 'mastered' : 'seen';
  });
}

export function onReadingChange(callback, signal) {
  window.addEventListener(change, callback, { signal });
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) callback();
  }, { signal });
}
