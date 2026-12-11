// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Expands the public Dynamo Google Calendar into the individual meetings that
// Google Calendar itself shows, for generate-events.js (docs site) and
// update-events.js (README table), and picks the ones the docs site lists.
//
// node-ical returns one object per UID. A recurring series is a single object:
// `start` is its first meeting, `rrule` the rule, `exdate` the deleted dates,
// and `recurrences` the instances someone edited, keyed by the UTC date of the
// slot they replace.

// rrule.js shifts a TZID rule's dates by the host's UTC offset, so they are the
// right instants only on a UTC host. node-ical also builds all-day dates at
// local midnight, and the generators print those as UTC dates. Pin the zone so
// a run on a laptop matches CI.
process.env.TZ = 'UTC';

const PACIFIC = 'America/Los_Angeles';
const DAY_MS = 24 * 60 * 60 * 1000;

// How far either side of now the generators expand recurring series. Their
// lists never reach past a month or two, so a year leaves room for a sparse
// calendar.
const WINDOW_MS = 365 * DAY_MS;

// An edited instance can move away from the slot it replaces. Expanding each rule
// this far past both ends of the range finds an instance that was moved into the
// range from a slot outside it.
const MOVE_MARGIN_MS = 31 * DAY_MS;

function isCancelled(event) {
  return String(event.status || '').toUpperCase() === 'CANCELLED';
}

/** The meetings one series holds in [from, to), with deletions and edits applied. */
function expandSeries(series, from, to) {
  // rrule.js compares UNTIL with each meeting's wall-clock time read as UTC, so
  // under a TZID it can add a meeting after the end or drop the last one.
  // Expand without UNTIL and apply it to the real instants instead.
  const { until, ...options } = series.rrule.origOptions;
  const rule = until ? new series.rrule.constructor(options) : series.rrule;
  const slots = rule
    .between(new Date(from.getTime() - MOVE_MARGIN_MS), new Date(to.getTime() + MOVE_MARGIN_MS), true)
    .filter((slot) => !until || slot <= until);

  const duration = (series.end || series.start) - series.start;
  const meetings = [];
  for (const slot of slots) {
    // node-ical keys both maps by the UTC date of the slot.
    const key = slot.toISOString().slice(0, 10);
    if (series.exdate && series.exdate[key]) continue;

    const edited = series.recurrences && series.recurrences[key];
    if (edited) {
      // Google marks a deleted single meeting either with an EXDATE on the
      // series or with a cancelled copy of the meeting.
      if (!isCancelled(edited)) meetings.push(edited);
      continue;
    }

    const { rrule, exdate, recurrences, ...fields } = series;
    meetings.push({ ...fields, start: slot, end: new Date(slot.getTime() + duration) });
  }
  return meetings;
}

/**
 * Every event that starts in [from, to), soonest first.
 *
 * `parsed` is node-ical's output. Each result is a node-ical event object, or a
 * copy of its series with `start` and `end` moved to the meeting, so the
 * generators read `summary`, `start`, `end`, `datetype`, `location` and
 * `description` the same way for both. Events with no title are dropped, as
 * the generators always did.
 *
 * Two events with the same title at the same instant are kept once: a calendar
 * can hold overlapping copies of one series.
 */
function occurrences(parsed, from, to) {
  const found = [];
  for (const event of Object.values(parsed)) {
    if (!event || event.type !== 'VEVENT' || !event.start || isCancelled(event)) continue;
    if (event.rrule) found.push(...expandSeries(event, from, to));
    else found.push(event);
  }

  const seen = new Set();
  return found
    .filter((event) => event.summary && event.start >= from && event.start < to)
    .sort((a, b) => a.start - b.start)
    .filter((event) => {
      const key = `${event.summary}\u0000${event.start.getTime()}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}

/**
 * A date's zero-padded year, month and day in `timeZone`.
 *
 * Assembled from named parts: toLocaleDateString('en-CA') is not guaranteed to
 * stay YYYY-MM-DD across ICU/CLDR updates (see node#45945).
 */
function dateParts(d, timeZone) {
  return Object.fromEntries(
    new Intl.DateTimeFormat('en-US', {
      timeZone,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    })
      .formatToParts(d)
      .map(({ type, value }) => [type, value]),
  );
}

/** The zone the docs site dates an event in: an all-day event is a bare date, kept in UTC. */
function displayZone(isAllDay) {
  return isAllDay ? 'UTC' : PACIFIC;
}

/** "YYYY-MM" of the month the docs grids file an event under. */
function monthOf(event) {
  const { year, month } = dateParts(event.start, displayZone(event.datetype === 'date'));
  return `${year}-${month}`;
}

/**
 * Splits `all` (soonest first) into the docs site's upcoming list, soonest
 * first, and its past list, latest first.
 *
 * resolveCalendarMonth() in calendar-today.ts opens the grids on this month
 * when it has events, else on the nearest event's month; once GENERATED_ON goes
 * stale, on the first upcoming event's month. Both lists carry every event in
 * those months, so the grid on show is never missing a meeting, plus at least
 * `minUpcoming` and `minPast` events for the agendas. "YYYY-MM" strings compare
 * in date order.
 */
function splitUpcomingPast(all, now, { minUpcoming, minPast }) {
  const hasEnded = (e) => (e.end || e.start) < now;
  const upcoming = all.filter((e) => !hasEnded(e));
  const past = all.filter(hasEnded).reverse();

  const today = dateParts(now, PACIFIC);
  const thisMonth = `${today.year}-${today.month}`;
  const nearest = upcoming[0] || past[0];
  const gridMonth = !nearest || all.some((e) => monthOf(e) === thisMonth) ? thisMonth : monthOf(nearest);
  // The stale-refresh month. An event still running from last month puts it
  // before gridMonth.
  const staleMonth = upcoming.length > 0 ? monthOf(upcoming[0]) : gridMonth;
  const [firstMonth, lastMonth] = [gridMonth, staleMonth].sort();

  return {
    upcoming: upcoming.filter((e, i) => i < minUpcoming || monthOf(e) <= lastMonth),
    past: past.filter((e, i) => i < minPast || monthOf(e) >= firstMonth),
  };
}

module.exports = { WINDOW_MS, dateParts, displayZone, occurrences, splitUpcomingPast };
