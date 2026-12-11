// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Checks occurrences.js against small calendars shaped like Google's export.
// Run: npm ci --prefix .github/scripts/events && npm test --prefix .github/scripts/events

// Start outside UTC, as a laptop would: occurrences.js has to pin the zone itself.
process.env.TZ = 'America/New_York';

const assert = require('node:assert/strict');
const test = require('node:test');
const { occurrences, splitUpcomingPast } = require('./occurrences');
const ical = require('node-ical');

/** A VCALENDAR holding `events`, each a list of content lines. */
function calendar(...events) {
  const body = events.map((lines) => ['BEGIN:VEVENT', ...lines, 'END:VEVENT'].join('\r\n'));
  return ['BEGIN:VCALENDAR', 'VERSION:2.0', ...body, 'END:VCALENDAR'].join('\r\n');
}

const parse = (...events) => ical.sync.parseICS(calendar(...events));

/** "<ISO start> <title>" for every event in [from, to). */
function list(parsed, from = '2026-09-01T00:00:00Z', to = '2027-03-01T00:00:00Z') {
  return occurrences(parsed, new Date(from), new Date(to)).map(
    (e) => `${e.start.toISOString()} ${e.summary}`,
  );
}

// A weekly 9:00 AM Pacific meeting, in the shape Google exports.
const WEEKLY = [
  'UID:weekly@google.com',
  'DTSTART;TZID=America/Los_Angeles:20261020T090000',
  'DTEND;TZID=America/Los_Angeles:20261020T100000',
  'RRULE:FREQ=WEEKLY;UNTIL=20261118T075959Z;BYDAY=TU',
  'STATUS:CONFIRMED',
  'SUMMARY:Weekly sync',
];

test('expands a series in Pacific time across the end of daylight time', () => {
  assert.deepEqual(list(parse(WEEKLY)), [
    '2026-10-20T16:00:00.000Z Weekly sync',
    '2026-10-27T16:00:00.000Z Weekly sync',
    '2026-11-03T17:00:00.000Z Weekly sync',
    '2026-11-10T17:00:00.000Z Weekly sync',
    '2026-11-17T17:00:00.000Z Weekly sync',
  ]);
});

test('keeps each meeting as long as the series', () => {
  const [first] = occurrences(parse(WEEKLY), new Date('2026-11-01T00:00:00Z'), new Date('2027-01-01T00:00:00Z'));
  assert.equal(first.end - first.start, 60 * 60 * 1000);
  assert.equal(first.rrule, undefined);
});

test('ends a series where its UNTIL falls, in any time zone', () => {
  // Google ends a series at local midnight before the first dropped meeting.
  const early = parse([
    'UID:early@google.com',
    'DTSTART;TZID=America/Los_Angeles:20261103T070000',
    'DTEND;TZID=America/Los_Angeles:20261103T080000',
    'RRULE:FREQ=WEEKLY;UNTIL=20261124T075959Z;BYDAY=TU',
    'SUMMARY:Early sync',
  ]);
  assert.deepEqual(list(early), [
    '2026-11-03T15:00:00.000Z Early sync',
    '2026-11-10T15:00:00.000Z Early sync',
    '2026-11-17T15:00:00.000Z Early sync',
  ]);
  const east = parse([
    'UID:east@google.com',
    'DTSTART;TZID=Asia/Shanghai:20261103T200000',
    'DTEND;TZID=Asia/Shanghai:20261103T210000',
    'RRULE:FREQ=WEEKLY;UNTIL=20261117T155959Z;BYDAY=TU',
    'SUMMARY:Evening sync',
  ]);
  assert.deepEqual(list(east), [
    '2026-11-03T12:00:00.000Z Evening sync',
    '2026-11-10T12:00:00.000Z Evening sync',
    '2026-11-17T12:00:00.000Z Evening sync',
  ]);
});

test('drops a deleted date', () => {
  const parsed = parse([
    ...WEEKLY,
    'EXDATE;TZID=America/Los_Angeles:20261027T090000',
    'EXDATE;TZID=America/Los_Angeles:20261110T090000',
  ]);
  assert.deepEqual(list(parsed), [
    '2026-10-20T16:00:00.000Z Weekly sync',
    '2026-11-03T17:00:00.000Z Weekly sync',
    '2026-11-17T17:00:00.000Z Weekly sync',
  ]);
});

test('shows an edited meeting at its new time, in place of its slot', () => {
  const parsed = parse(WEEKLY, [
    'UID:weekly@google.com',
    'RECURRENCE-ID;TZID=America/Los_Angeles:20261103T090000',
    'DTSTART;TZID=America/Los_Angeles:20261104T140000',
    'DTEND;TZID=America/Los_Angeles:20261104T150000',
    'STATUS:CONFIRMED',
    'SUMMARY:Weekly sync (moved)',
  ]);
  assert.deepEqual(list(parsed, '2026-11-01T00:00:00Z', '2026-11-12T00:00:00Z'), [
    '2026-11-04T22:00:00.000Z Weekly sync (moved)',
    '2026-11-10T17:00:00.000Z Weekly sync',
  ]);
});

test('drops a cancelled meeting', () => {
  const parsed = parse(WEEKLY, [
    'UID:weekly@google.com',
    'RECURRENCE-ID;TZID=America/Los_Angeles:20261103T090000',
    'DTSTART;TZID=America/Los_Angeles:20261103T090000',
    'DTEND;TZID=America/Los_Angeles:20261103T100000',
    'STATUS:CANCELLED',
    'SUMMARY:Weekly sync',
  ]);
  assert.deepEqual(list(parsed, '2026-11-01T00:00:00Z', '2026-11-12T00:00:00Z'), [
    '2026-11-10T17:00:00.000Z Weekly sync',
  ]);
});

test('finds a meeting moved into the range from a slot outside it', () => {
  const parsed = parse(WEEKLY, [
    'UID:weekly@google.com',
    'RECURRENCE-ID;TZID=America/Los_Angeles:20261020T090000',
    'DTSTART;TZID=America/Los_Angeles:20261112T090000',
    'DTEND;TZID=America/Los_Angeles:20261112T100000',
    'STATUS:CONFIRMED',
    'SUMMARY:Weekly sync',
  ]);
  assert.deepEqual(list(parsed, '2026-11-11T00:00:00Z', '2026-11-14T00:00:00Z'), [
    '2026-11-12T17:00:00.000Z Weekly sync',
  ]);
});

test('lists a series once when the calendar holds two copies of it', () => {
  const copy = WEEKLY.map((line) => (line.startsWith('UID:') ? 'UID:copy@google.com' : line));
  assert.equal(list(parse(WEEKLY, copy)).length, 5);
});

test('orders series and one-off events together, keeping different titles at one time', () => {
  const parsed = parse(
    WEEKLY,
    ['UID:meetup@google.com', 'DTSTART:20261023T010000Z', 'DTEND:20261023T040000Z', 'SUMMARY:Meetup'],
    ['UID:office@google.com', 'DTSTART:20261027T160000Z', 'DTEND:20261027T170000Z', 'SUMMARY:Office hours'],
  );
  const events = list(parsed, '2026-10-01T00:00:00Z', '2026-11-01T00:00:00Z');
  assert.deepEqual(events.slice(0, 2), [
    '2026-10-20T16:00:00.000Z Weekly sync',
    '2026-10-23T01:00:00.000Z Meetup',
  ]);
  assert.deepEqual(events.slice(2).sort(), [
    '2026-10-27T16:00:00.000Z Office hours',
    '2026-10-27T16:00:00.000Z Weekly sync',
  ]);
});

test('keeps one-off events in range and drops cancelled ones', () => {
  const parsed = parse(
    [
      'UID:meetup@google.com',
      'DTSTART:20261016T010000Z',
      'DTEND:20261016T040000Z',
      'STATUS:CONFIRMED',
      'SUMMARY:Meetup',
    ],
    [
      'UID:later@google.com',
      'DTSTART:20270416T010000Z',
      'DTEND:20270416T040000Z',
      'SUMMARY:Out of range',
    ],
    [
      'UID:off@google.com',
      'DTSTART:20261020T010000Z',
      'DTEND:20261020T040000Z',
      'STATUS:CANCELLED',
      'SUMMARY:Called off',
    ],
  );
  assert.deepEqual(list(parsed), ['2026-10-16T01:00:00.000Z Meetup']);
});

test('dates an all-day series at UTC midnight and keeps it all-day', () => {
  const parsed = parse([
    'UID:allday@google.com',
    'DTSTART;VALUE=DATE:20261201',
    'DTEND;VALUE=DATE:20261202',
    'RRULE:FREQ=WEEKLY;COUNT=2',
    'SUMMARY:Office hours',
  ]);
  const events = occurrences(parsed, new Date('2026-09-01T00:00:00Z'), new Date('2027-03-01T00:00:00Z'));
  assert.deepEqual(
    events.map((e) => [e.start.toISOString(), e.datetype]),
    [
      ['2026-12-01T00:00:00.000Z', 'date'],
      ['2026-12-08T00:00:00.000Z', 'date'],
    ],
  );
});

// splitUpcomingPast() works on any event objects: title, start, end.
const meeting = (iso) => ({ summary: 'Sync', start: new Date(iso), end: new Date(Date.parse(iso) + 60 * 60 * 1000) });
const days = ({ upcoming, past }) => ({
  upcoming: upcoming.map((e) => e.start.toISOString().slice(0, 10)),
  past: past.map((e) => e.start.toISOString().slice(0, 10)),
});
const MIN = { minUpcoming: 1, minPast: 1 };

test('lists every meeting in the current month, past the minimums', () => {
  const all = [
    '2026-11-20T17:00:00Z',
    '2026-12-01T05:00:00Z', // Nov 30, 9:00 PM Pacific: filed under November
    '2026-12-03T17:00:00Z',
    '2026-12-10T17:00:00Z',
    '2026-12-31T17:00:00Z',
    '2027-01-07T17:00:00Z',
  ].map(meeting);
  assert.deepEqual(days(splitUpcomingPast(all, new Date('2026-12-08T20:00:00Z'), MIN)), {
    upcoming: ['2026-12-10', '2026-12-31'],
    past: ['2026-12-03'],
  });
});

test('lists the whole next month when nothing is on this month', () => {
  const all = ['2026-11-20T17:00:00Z', '2027-01-07T17:00:00Z', '2027-01-28T17:00:00Z', '2027-02-04T17:00:00Z'].map(meeting);
  assert.deepEqual(days(splitUpcomingPast(all, new Date('2026-12-08T20:00:00Z'), MIN)), {
    upcoming: ['2027-01-07', '2027-01-28'],
    past: ['2026-11-20'],
  });
});

test('lists the whole next month once this month is over, for a stale refresh', () => {
  const all = ['2026-12-03T17:00:00Z', '2026-12-29T17:00:00Z', '2027-01-07T17:00:00Z', '2027-01-28T17:00:00Z'].map(meeting);
  assert.deepEqual(days(splitUpcomingPast(all, new Date('2027-01-01T07:00:00Z'), MIN)), {
    upcoming: ['2027-01-07', '2027-01-28'],
    past: ['2026-12-29', '2026-12-03'],
  });
});

test('lists all of last month while an event from it is still running, for a stale refresh', () => {
  const all = ['2026-11-03T17:00:00Z', '2026-11-10T17:00:00Z', '2026-11-17T17:00:00Z', '2026-12-10T17:00:00Z'].map(meeting);
  // Nov 30 to Dec 2: UPCOMING_EVENTS[0] on Dec 1, so a stale grid opens on November.
  all.splice(3, 0, { summary: 'Summit', start: new Date('2026-11-30T17:00:00Z'), end: new Date('2026-12-02T17:00:00Z') });
  assert.deepEqual(days(splitUpcomingPast(all, new Date('2026-12-01T20:00:00Z'), MIN)), {
    upcoming: ['2026-11-30', '2026-12-10'],
    past: ['2026-11-17', '2026-11-10', '2026-11-03'],
  });
});

test('lists the latest past month when nothing is upcoming', () => {
  const all = ['2026-10-15T17:00:00Z', '2026-11-05T17:00:00Z', '2026-11-19T17:00:00Z'].map(meeting);
  assert.deepEqual(days(splitUpcomingPast(all, new Date('2026-12-08T20:00:00Z'), MIN)), {
    upcoming: [],
    past: ['2026-11-19', '2026-11-05'],
  });
});
