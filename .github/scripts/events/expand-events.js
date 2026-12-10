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
// expandEvents() turns that into a flat list of dated instances shaped like
// the VEVENTs the generators already consume (summary, start, end, datetype,
// location, description, status), so callers only change where the list comes
// from.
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

const DAY_MS = 24 * 60 * 60 * 1000;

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
  const p = Object.fromEntries(f.formatToParts(new Date(ms)).map(({ type, value }) => [type, Number(value)]));
  return p;
}

// Wall-clock offset (local minus UTC) of `tz` at the given instant, in ms.
function offsetAt(tz, ms) {
  const p = partsIn(tz, ms);
  const asUtc = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second);
  return asUtc - Math.floor(ms / 1000) * 1000;
}

// The instant at which the clock in `tz` reads the given wall time.
function wallToInstant(tz, y, mo, d, h, mi, s) {
  const guess = Date.UTC(y, mo - 1, d, h, mi, s);
  let t = guess - offsetAt(tz, guess);
  // Re-check across a DST boundary, where the offset at the guess and at the
  // answer differ.
  const second = guess - offsetAt(tz, t);
  if (second !== t) t = second;
  return t;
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

function validZone(tz) {
  if (!tz) return 'UTC';
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: tz });
    return tz;
  } catch (_) {
    return 'UTC'; // unknown zone name: treat the wall time as UTC
  }
}

function expandSeries(master, from, to) {
  const tz = validZone(master.start.tz);
  const allDay = master.datetype === 'date';
  const durationMs = (master.end || master.start) - master.start;

  // The series' wall-clock start (all-day events carry their date in UTC).
  const wall = allDay
    ? {
        year: master.start.getUTCFullYear(),
        month: master.start.getUTCMonth() + 1,
        day: master.start.getUTCDate(),
        hour: 0,
        minute: 0,
        second: 0,
      }
    : partsIn(tz, master.start.getTime());

  // Floating copy of the series: wall-clock fields stored as UTC fields.
  const RRule = master.rrule.constructor;
  const until = master.rrule.origOptions.until;
  const floating = new RRule({
    ...master.rrule.origOptions,
    tzid: undefined,
    until: undefined,
    dtstart: new Date(Date.UTC(wall.year, wall.month - 1, wall.day, wall.hour, wall.minute, wall.second)),
  });
  // Pad the window: a floating wall time is up to ~14h away from its instant.
  const raw = floating.between(new Date(from.getTime() - 2 * DAY_MS), new Date(to.getTime() + 2 * DAY_MS), true);

  const excluded = new Set(
    Object.values(master.exdate || {})
      .filter((d) => d instanceof Date)
      .map((d) => d.getTime()),
  );
  const overrides = new Map(
    Object.values(master.recurrences || {})
      .filter((o) => o && o.recurrenceid instanceof Date)
      .map((o) => [o.recurrenceid.getTime(), o]),
  );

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
      const oStart = override.start.getTime();
      out.push(instance(master, oStart, (override.end || override.start).getTime(), { ...override }));
    } else {
      out.push(instance(master, startMs, startMs + durationMs));
    }
  }

  // Keep only instances that overlap the requested window.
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
    } else {
      out.push(e);
    }
  }
  return out;
}

module.exports = { expandEvents, wallToInstant };
