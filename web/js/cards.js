// Checks every kind of result card shares. No imports, so any spec's module can use it.

// The same JSON value, whatever order an object's keys are in.
export function sameJSON(a, b) {
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((v, i) => sameJSON(v, b[i]));
  if (a && typeof a === 'object') {
    if (!b || typeof b !== 'object' || Array.isArray(b)) return false;
    const keys = Object.keys(a);
    return keys.length === Object.keys(b).length && keys.every((k) => Object.hasOwn(b, k) && sameJSON(a[k], b[k]));
  }
  return a === b;
}

// How many of an object's own keys aren't in `allowed`. A recorded card is committed and published
// as submitted, so a field the spec doesn't define is refused, not ignored. Only counted: the
// problems a check reports never repeat text from a card.
export const unknownKeys = (value, allowed) =>
  value && typeof value === 'object' && !Array.isArray(value) ? Object.keys(value).filter((k) => !allowed.includes(k)).length : 0;

// Exactly what Date.prototype.toISOString() writes. Date.parse() alone also accepts free text
// ("1 Jan 2026 (anything at all)").
export function isIsoDate(value) {
  if (typeof value !== 'string' || value.length > 30) return false;
  const time = Date.parse(value);
  return Number.isFinite(time) && new Date(time).toISOString() === value;
}

export const isVersion = (value) => typeof value === 'string' && /^\d{1,4}\.\d{1,4}\.\d{1,4}$/.test(value);
