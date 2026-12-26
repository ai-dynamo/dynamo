// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Shared by generate-events.js (docs site) and update-events.js (README table).
//
// node-ical returns one VEVENT per recurring *series*, with the first
// occurrence's start and an `rrule`. It does not expand the series, so a
// generator that reads `e.start` directly shows a recurring meeting once, on
// its first date, and never again. Exceptions (EXDATE, and single occurrences
// edited in Google Calendar, which arrive as RECURRENCE-ID overrides) are
// nested under the series rather than listed at top level.
//
// Timezones: `rrule.between()` on the parsed series cannot be used for the
// instants. For a series with a TZID it returns dates whose real instant depends
// on the timezone of the machine running the script (the same series came back
// as 17:00Z, 01:00Z and 10:00Z on Pacific, UTC and Tokyo hosts). CI runs in UTC
// and a laptop does not, so that would be right in one place and wrong in the
// other. Instead the series is rebuilt with its wall-clock start as a floating
// UTC date, so the recurrence maths (weekday, interval, DST-free days) never
// touches a host timezone, and each occurrence's wall time is then converted to
// a real instant in the event's own timezone. That also keeps a 5pm meeting at
// 5pm across a DST change.
//
// All-day (VALUE=DATE) events have the same problem in another form: node-ical
// gives date-only values at the host's local midnight, except a recurring
// series' own start, which comes back at UTC midnight on hosts east of UTC.
// Every date-only value is therefore reduced to its calendar day before it is
// compared or subtracted, and instances are emitted at UTC midnight, which is
// what the generators format all-day events with.

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_CANDIDATES = 2000;

const formatters = new Map();
function partsIn(tz, ms) {
  let f = formatters.get(tz);
  if (!f) {
    f = new Intl.DateTimeFormat('en-US', {
      timeZone: tz,
      hourCycle: 'h23',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    formatters.set(tz, f);
  }
  return Object.fromEntries(f.formatToParts(new Date(ms)).map(({ type, value }) => [type, Number(value)]));
}

// Wall-clock offset (local minus UTC) of `tz` at the given instant, in ms.
function offsetAt(tz, ms) {
  const p = partsIn(tz, ms);
  const asUtc = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second);
  return asUtc - Math.floor(ms / 1000) * 1000;
}

// The instant at which the clock in `tz` reads the given wall time.
//
// Around a DST change a wall time can occur twice (clocks go back) or not at
// all (clocks go forward). RFC 5545 section 3.3.5 says to use the first
// occurrence in the first case and the UTC offset from before the gap in the
// second, so 02:30 on a spring-forward day becomes 03:30 local.
function wallToInstant(tz, y, mo, d, h, mi, s) {
  const guess = Date.UTC(y, mo - 1, d, h, mi, s);
  const before = offsetAt(tz, guess - DAY_MS);
  const after = offsetAt(tz, guess + DAY_MS);
  if (before === after) return guess - before;

  const offsets = [before, after];
  const candidates = offsets.map((off) => guess - off).filter((t, i) => offsetAt(tz, t) === offsets[i]);
  if (candidates.length === 0) return guess - before; // inside a gap
  return Math.min(...candidates); // ambiguous: first occurrence
}

// UTC-midnight timestamp of a date-only value's calendar day.
function calendarDay(d) {
  return d.dateOnly
    ? Date.UTC(d.getFullYear(), d.getMonth(), d.getDate())
    : Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
}

function validZone(tz) {
  if (!tz) return 'UTC';
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: tz });
    return tz;
  } catch (_) {
    return 'UTC'; // unknown zone name: treat the wall time as UTC
  }
}

function instance(base, startMs, endMs, overrides) {
  return {
    ...base,
    ...overrides,
    start: new Date(startMs),
    end: new Date(endMs),
    // An expanded instance is a single dated event, not a series.
    rrule: undefined,
    recurrences: undefined,
    exdate: undefined,
  };
}

function expandSeries(master, from, to) {
  const tz = validZone(master.start.tz);
  const allDay = master.datetype === 'date';
  const startOf = (d) => (allDay ? calendarDay(d) : d.getTime());
  const endOf = (e) => startOf(e.end || e.start);

  const masterStart = startOf(master.start);
  const durationMs = allDay ? Math.max(DAY_MS, endOf(master) - masterStart) : (master.end || master.start) - master.start;

  // The series' wall-clock start (an all-day event's date is its calendar day).
  const wall = partsIn(allDay ? 'UTC' : tz, masterStart);

  // Floating copy of the series: wall-clock fields stored as UTC fields. UNTIL
  // stays as a padded upper bound so a series that ended long ago (or a very
  // frequent one) does not generate candidates all the way to `to`; the exact
  // check happens below, on real instants.
  const RRule = master.rrule.constructor;
  const until = master.rrule.origOptions.until;
  const floating = new RRule({
    ...master.rrule.origOptions,
    tzid: undefined,
    until: until ? new Date(until.getTime() + 2 * DAY_MS) : undefined,
    dtstart: new Date(Date.UTC(wall.year, wall.month - 1, wall.day, wall.hour, wall.minute, wall.second)),
  });
  // Pad the window: a floating wall time is up to ~14h away from its instant,
  // and an occurrence starting before `from` can still run into the window.
  // Stop at MAX_CANDIDATES (a daily series in a 545-day window has about 550).
  // A sub-daily series with no end otherwise expands to millions of instances,
  // and `out.push(...)` in expandEvents() throws on a list that long.
  const raw = floating.between(
    new Date(from.getTime() - 2 * DAY_MS - durationMs),
    new Date(to.getTime() + 2 * DAY_MS),
    true,
    (_, n) => n < MAX_CANDIDATES,
  );
  if (raw.length === MAX_CANDIDATES) {
    console.warn(`expand-events: "${String(master.summary).slice(0, 80)}" reached ${MAX_CANDIDATES} candidates; later ones are skipped.`);
  }

  const excluded = new Set(
    Object.values(master.exdate || {})
      .filter((d) => d instanceof Date)
      .map(startOf),
  );
  const overrides = new Map(
    Object.values(master.recurrences || {})
      .filter((o) => o && o.recurrenceid instanceof Date)
      .map((o) => [startOf(o.recurrenceid), o]),
  );
  const overrideInstance = (o) => instance(master, startOf(o.start), endOf(o), { ...o });

  const used = new Set();
  const out = [];
  for (const f of raw) {
    const startMs = allDay
      ? f.getTime()
      : wallToInstant(tz, f.getUTCFullYear(), f.getUTCMonth() + 1, f.getUTCDate(), f.getUTCHours(), f.getUTCMinutes(), f.getUTCSeconds());

    // UNTIL is a real instant; check it after conversion, not on floating dates.
    if (until && startMs > until.getTime()) continue;
    if (excluded.has(startMs)) continue;

    const override = overrides.get(startMs);
    if (override) {
      used.add(startMs);
      out.push(overrideInstance(override));
    } else {
      out.push(instance(master, startMs, startMs + durationMs));
    }
  }

  // An edited occurrence can sit in the window even though the slot it
  // replaced does not (an old slot moved forward, or a new one moved back).
  for (const [key, o] of overrides) {
    if (!used.has(key) && !excluded.has(key)) out.push(overrideInstance(o));
  }

  return out.filter((e) => e.end >= from && e.start <= to);
}

/**
 * Flatten a node-ical result into dated VEVENT-like instances.
 *
 * @param {object} events  result of ical.async.fromURL / parseICS
 * @param {{from: Date, to: Date}} window  range to expand recurring series over
 * @returns {object[]} instances, unsorted; CANCELLED ones are left in so the
 *   caller's existing status filter keeps working
 */
function expandEvents(events, { from, to }) {
  const out = [];
  for (const e of Object.values(events)) {
    if (e.type !== 'VEVENT' || !e.start || !e.summary) continue;
    if (e.rrule) {
      out.push(...expandSeries(e, from, to));
    } else if (e.datetype === 'date') {
      out.push({ ...e, start: new Date(calendarDay(e.start)), end: e.end ? new Date(calendarDay(e.end)) : e.end });
    } else {
      out.push(e);
    }
  }
  return out;
}

module.exports = { expandEvents, wallToInstant };
