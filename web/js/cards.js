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

// How many fields of a card its spec doesn't define. A recorded card is committed and published as
// submitted, so such a field is refused, not ignored. They're only counted, because the problems a
// check reports never repeat text from a card.
//
// shape: the allowed fields. A field's own shape is null for a plain value (a number, a string),
// [shape] for a list, an object for nested fields, or undefined if another check covers it whole.
export function unknownFields(value, shape) {
  if (shape === undefined || value === null || typeof value !== 'object') return 0; // a missing object is another check's
  const count = (values) => values.reduce((a, b) => a + b, 0);
  if (Array.isArray(shape) && Array.isArray(value)) return count(value.map((v) => unknownFields(v, shape[0])));
  if (shape === null || Array.isArray(shape) || Array.isArray(value)) return 1;
  return count(Object.keys(value).map((k) => (Object.hasOwn(shape, k) ? unknownFields(value[k], shape[k]) : 1)));
}

export const UNKNOWN_FIELDS = "The card has fields its spec doesn't define.";

// Exactly what Date.prototype.toISOString() writes. Date.parse() alone also accepts free text
// ("1 Jan 2026 (anything at all)").
export function isIsoDate(value) {
  if (typeof value !== 'string' || value.length > 30) return false;
  const time = Date.parse(value);
  return Number.isFinite(time) && new Date(time).toISOString() === value;
}

export const isVersion = (value) => typeof value === 'string' && /^\d{1,4}\.\d{1,4}\.\d{1,4}$/.test(value);
