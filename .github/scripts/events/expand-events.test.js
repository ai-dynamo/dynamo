// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Tests for expand-events.js. No network: every case parses an inline ICS.
//
//   cd .github/scripts/events && npm ci && npm test

const test = require('node:test');
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const ical = require('node-ical');
const { expandEvents } = require('./expand-events');

const DAY = 24 * 60 * 60 * 1000;
const iso = (events) => events.map((e) => e.start.toISOString());

function parse(...vevents) {
  const ics = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//test//EN', ...vevents, 'END:VCALENDAR'].join('\r\n');
  return ical.sync.parseICS(ics);
}

function vevent(lines) {
  return ['BEGIN:VEVENT', ...lines, 'END:VEVENT'].join('\r\n');
}

const window = (from, to) => ({ from: new Date(from), to: new Date(to) });

// Biweekly Thursdays 5pm Pacific, first on 2026-11-12 (the SIG Engines shape).
const biweekly = (extra = []) =>
  vevent([
    'UID:series@test',
    'SUMMARY:Biweekly',
    'DTSTART;TZID=America/Los_Angeles:20261112T170000',
    'DTEND;TZID=America/Los_Angeles:20261112T180000',
    'RRULE:FREQ=WEEKLY;INTERVAL=2;BYDAY=TH',
    ...extra,
  ]);

test('a recurring series expands to every occurrence in the window', () => {
  const out = expandEvents(parse(biweekly()), window('2026-11-01T00:00:00Z', '2027-01-15T00:00:00Z'));
  // 5pm PST is 01:00Z the next day.
  assert.deepEqual(iso(out), [
    '2026-11-13T01:00:00.000Z',
    '2026-11-27T01:00:00.000Z',
    '2026-12-11T01:00:00.000Z',
    '2026-12-25T01:00:00.000Z',
    '2027-01-08T01:00:00.000Z',
  ]);
  for (const e of out) assert.equal(e.end - e.start, 60 * 60 * 1000);
});

test('instances are plain events, not series', () => {
  const [e] = expandEvents(parse(biweekly()), window('2026-11-01T00:00:00Z', '2026-11-20T00:00:00Z'));
  assert.equal(e.summary, 'Biweekly');
  assert.equal(e.rrule, undefined);
  assert.equal(e.recurrences, undefined);
});

test('EXDATE removes that occurrence', () => {
  const ics = parse(biweekly(['EXDATE;TZID=America/Los_Angeles:20261126T170000']));
  const out = expandEvents(ics, window('2026-11-01T00:00:00Z', '2026-12-31T00:00:00Z'));
  assert.deepEqual(iso(out), ['2026-11-13T01:00:00.000Z', '2026-12-11T01:00:00.000Z', '2026-12-25T01:00:00.000Z']);
});

test('an edited single occurrence (RECURRENCE-ID) replaces the generated one', () => {
  const override = vevent([
    'UID:series@test',
    'SUMMARY:Biweekly (moved)',
    'RECURRENCE-ID;TZID=America/Los_Angeles:20261126T170000',
    'DTSTART;TZID=America/Los_Angeles:20261127T100000',
    'DTEND;TZID=America/Los_Angeles:20261127T110000',
  ]);
  const out = expandEvents(parse(biweekly(), override), window('2026-11-01T00:00:00Z', '2026-12-05T00:00:00Z'));
  assert.deepEqual(iso(out), ['2026-11-13T01:00:00.000Z', '2026-11-27T18:00:00.000Z']);
  assert.equal(out[1].summary, 'Biweekly (moved)');
});

test('a wall-clock time is kept across a DST change', () => {
  // Weekly 5pm Pacific; US DST starts 2027-03-14.
  const weekly = vevent([
    'UID:w@test',
    'SUMMARY:Weekly',
    'DTSTART;TZID=America/Los_Angeles:20270304T170000',
    'DTEND;TZID=America/Los_Angeles:20270304T180000',
    'RRULE:FREQ=WEEKLY;BYDAY=TH',
  ]);
  const out = expandEvents(parse(weekly), window('2027-03-01T00:00:00Z', '2027-03-31T00:00:00Z'));
  assert.deepEqual(iso(out), [
    '2027-03-05T01:00:00.000Z', // Mar 4, PST (UTC-8)
    '2027-03-12T01:00:00.000Z', // Mar 11, PST
    '2027-03-19T00:00:00.000Z', // Mar 18, PDT (UTC-7): still 5pm local
    '2027-03-26T00:00:00.000Z',
  ]);
});

test('a series in another timezone is converted from that zone', () => {
  const ny = vevent([
    'UID:ny@test',
    'SUMMARY:NY',
    'DTSTART;TZID=America/New_York:20261105T113000',
    'DTEND;TZID=America/New_York:20261105T123000',
    'RRULE:FREQ=WEEKLY;INTERVAL=2;BYDAY=TH',
  ]);
  const out = expandEvents(parse(ny), window('2026-11-01T00:00:00Z', '2026-12-10T00:00:00Z'));
  // 11:30 EST is 16:30Z.
  assert.deepEqual(iso(out), ['2026-11-05T16:30:00.000Z', '2026-11-19T16:30:00.000Z', '2026-12-03T16:30:00.000Z']);
});

test('UNTIL and COUNT end a series', () => {
  const until = vevent([
    'UID:u@test',
    'SUMMARY:Until',
    'DTSTART;TZID=America/Los_Angeles:20261112T170000',
    'DTEND;TZID=America/Los_Angeles:20261112T180000',
    'RRULE:FREQ=WEEKLY;BYDAY=TH;UNTIL=20261127T010000Z',
  ]);
  assert.deepEqual(iso(expandEvents(parse(until), window('2026-11-01T00:00:00Z', '2027-03-01T00:00:00Z'))), [
    '2026-11-13T01:00:00.000Z',
    '2026-11-20T01:00:00.000Z',
    '2026-11-27T01:00:00.000Z', // UNTIL is inclusive
  ]);

  const count = vevent([
    'UID:c@test',
    'SUMMARY:Count',
    'DTSTART;TZID=America/Los_Angeles:20261112T170000',
    'DTEND;TZID=America/Los_Angeles:20261112T180000',
    'RRULE:FREQ=DAILY;COUNT=2',
  ]);
  assert.equal(expandEvents(parse(count), window('2026-11-01T00:00:00Z', '2027-03-01T00:00:00Z')).length, 2);
});

test('an all-day series keeps its calendar date', () => {
  const allDay = vevent([
    'UID:a@test',
    'SUMMARY:All day',
    'DTSTART;VALUE=DATE:20261112',
    'DTEND;VALUE=DATE:20261113',
    'RRULE:FREQ=WEEKLY;BYDAY=TH',
  ]);
  const out = expandEvents(parse(allDay), window('2026-11-01T00:00:00Z', '2026-12-01T00:00:00Z'));
  assert.deepEqual(iso(out), ['2026-11-12T00:00:00.000Z', '2026-11-19T00:00:00.000Z', '2026-11-26T00:00:00.000Z']);
  assert.ok(out.every((e) => e.datetype === 'date'));
});

test('a non-recurring event passes through unchanged', () => {
  const one = vevent([
    'UID:o@test',
    'SUMMARY:One-off',
    'DTSTART:20261216T180000Z',
    'DTEND:20261216T190000Z',
    'STATUS:CONFIRMED',
  ]);
  const out = expandEvents(parse(one), window('2026-11-01T00:00:00Z', '2027-03-01T00:00:00Z'));
  assert.deepEqual(iso(out), ['2026-12-16T18:00:00.000Z']);
});

// Weekly Thursday all-day series, 2 days long, with one excluded and one moved occurrence.
const allDaySeries = () => [
  vevent([
    'UID:ad@test',
    'SUMMARY:Offsite',
    'DTSTART;VALUE=DATE:20261112',
    'DTEND;VALUE=DATE:20261114',
    'RRULE:FREQ=WEEKLY;BYDAY=TH',
    'EXDATE;VALUE=DATE:20261119',
  ]),
  vevent([
    'UID:ad@test',
    'SUMMARY:Offsite (moved)',
    'RECURRENCE-ID;VALUE=DATE:20261126',
    'DTSTART;VALUE=DATE:20261127',
    'DTEND;VALUE=DATE:20261128',
  ]),
];

test('all-day exclusions, edits and spans use calendar days', () => {
  const out = expandEvents(parse(...allDaySeries()), window('2026-11-01T00:00:00Z', '2026-12-08T00:00:00Z')).sort((a, b) => a.start - b.start);
  assert.deepEqual(iso(out), ['2026-11-12T00:00:00.000Z', '2026-11-27T00:00:00.000Z', '2026-12-03T00:00:00.000Z']);
  assert.deepEqual(
    out.map((e) => (e.end - e.start) / DAY),
    [2, 1, 2],
  );
  assert.equal(out[1].summary, 'Offsite (moved)');
});

test('instants do not depend on the timezone of the host', () => {
  // The same calendar evaluated in several host zones must give identical results:
  // a timed series with an exclusion, and an all-day series with an exclusion,
  // an edit and a two-day span.
  const script = `
    const ical = require('node-ical');
    const { expandEvents } = require('./expand-events');
    const ics = ${JSON.stringify(
      [
        'BEGIN:VCALENDAR',
        'VERSION:2.0',
        'PRODID:-//t//EN',
        biweekly(['EXDATE;TZID=America/Los_Angeles:20261126T170000']),
        ...allDaySeries(),
        'END:VCALENDAR',
      ].join('\r\n'),
    )};
    const out = expandEvents(ical.sync.parseICS(ics), { from: new Date('2026-11-01T00:00:00Z'), to: new Date('2027-02-01T00:00:00Z') });
    out.sort((a, b) => a.start - b.start || a.summary.localeCompare(b.summary));
    process.stdout.write(JSON.stringify(out.map((e) => [e.summary, e.start.toISOString(), e.end.toISOString()])));
  `;
  const zones = ['America/Los_Angeles', 'UTC', 'Asia/Tokyo', 'Pacific/Auckland', 'Pacific/Kiritimati', 'Pacific/Honolulu'];
  const results = zones.map((TZ) => {
    const r = spawnSync(process.execPath, ['-e', script], { cwd: __dirname, env: { ...process.env, TZ }, encoding: 'utf8' });
    assert.equal(r.status, 0, r.stderr);
    return r.stdout;
  });
  assert.equal(new Set(results).size, 1, `host timezones disagree:\n${zones.map((z, i) => `${z}: ${results[i]}`).join('\n')}`);
  const rows = JSON.parse(results[0]);
  assert.deepEqual(rows[0], ['Offsite', '2026-11-12T00:00:00.000Z', '2026-11-14T00:00:00.000Z']);
  assert.ok(rows.some((r) => r[0] === 'Biweekly' && r[1] === '2026-12-11T01:00:00.000Z'));
  assert.ok(!rows.some((r) => r[0] === 'Offsite' && r[1].startsWith('2026-11-19')), 'excluded all-day occurrence leaked');
});

test('a wall time inside a spring-forward gap uses the offset from before the gap', () => {
  // Weekly Sunday 02:30 Pacific. 2027-03-14 02:30 does not exist (clocks jump
  // 02:00 -> 03:00), so RFC 5545 gives 03:30 PDT = 10:30Z.
  const weekly = vevent([
    'UID:g@test',
    'SUMMARY:Gap',
    'DTSTART;TZID=America/Los_Angeles:20270307T023000',
    'DTEND;TZID=America/Los_Angeles:20270307T033000',
    'RRULE:FREQ=WEEKLY;BYDAY=SU',
  ]);
  const out = expandEvents(parse(weekly), window('2027-03-01T00:00:00Z', '2027-03-25T00:00:00Z'));
  assert.deepEqual(iso(out), [
    '2027-03-07T10:30:00.000Z', // 02:30 PST
    '2027-03-14T10:30:00.000Z', // gap: 03:30 PDT
    '2027-03-21T09:30:00.000Z', // 02:30 PDT
  ]);
});

test('an ambiguous wall time during fall-back uses its first occurrence', () => {
  // Weekly Sunday 01:30 Pacific. 2027-11-07 01:30 happens twice; take the PDT one.
  const weekly = vevent([
    'UID:f@test',
    'SUMMARY:Ambiguous',
    'DTSTART;TZID=America/Los_Angeles:20271031T013000',
    'DTEND;TZID=America/Los_Angeles:20271031T023000',
    'RRULE:FREQ=WEEKLY;BYDAY=SU',
  ]);
  const out = expandEvents(parse(weekly), window('2027-10-25T00:00:00Z', '2027-11-20T00:00:00Z'));
  assert.deepEqual(iso(out), [
    '2027-10-31T08:30:00.000Z', // 01:30 PDT
    '2027-11-07T08:30:00.000Z', // first of two 01:30s (PDT)
    '2027-11-14T09:30:00.000Z', // 01:30 PST
  ]);
});

test('an occurrence that starts before the window but runs into it is kept', () => {
  // Monthly, 8 days long: the Nov 5 occurrence runs to Nov 13.
  const monthly = vevent([
    'UID:m@test',
    'SUMMARY:Long',
    'DTSTART;TZID=America/Los_Angeles:20261105T100000',
    'DTEND;TZID=America/Los_Angeles:20261113T100000',
    'RRULE:FREQ=MONTHLY',
  ]);
  const out = expandEvents(parse(monthly), window('2026-11-10T00:00:00Z', '2026-11-30T00:00:00Z'));
  assert.deepEqual(iso(out), ['2026-11-05T18:00:00.000Z']);
});

test('an edited occurrence is kept when the slot it replaced is outside the window', () => {
  const override = vevent([
    'UID:series@test',
    'SUMMARY:Biweekly (moved later)',
    'RECURRENCE-ID;TZID=America/Los_Angeles:20261126T170000',
    'DTSTART;TZID=America/Los_Angeles:20261215T100000',
    'DTEND;TZID=America/Los_Angeles:20261215T110000',
  ]);
  // The Nov 26 slot is before this window; its replacement (Dec 15) is inside it.
  const out = expandEvents(parse(biweekly(), override), window('2026-12-05T00:00:00Z', '2026-12-20T00:00:00Z')).sort((a, b) => a.start - b.start);
  assert.deepEqual(iso(out), ['2026-12-11T01:00:00.000Z', '2026-12-15T18:00:00.000Z']);
  assert.equal(out[1].summary, 'Biweekly (moved later)');
});

test('a very frequent series that has already ended is not enumerated to the window end', () => {
  const secondly = vevent([
    'UID:s@test',
    'SUMMARY:Burst',
    'DTSTART:20261101T000000Z',
    'DTEND:20261101T000001Z',
    'RRULE:FREQ=SECONDLY;UNTIL=20261101T000010Z',
  ]);
  const out = expandEvents(parse(secondly), window('2026-11-01T00:00:00Z', '2027-06-01T00:00:00Z'));
  assert.equal(out.length, 11); // 00:00:00 .. 00:00:10, UNTIL inclusive
});

test('a sub-daily series with no end is capped instead of crashing', (t) => {
  const warn = t.mock.method(console, 'warn', () => {});
  const minutely = vevent([
    'UID:m@test',
    'SUMMARY:Every five minutes',
    'DTSTART:20261201T000000Z',
    'DTEND:20261201T000100Z',
    'RRULE:FREQ=MINUTELY;INTERVAL=5',
  ]);
  const out = expandEvents(parse(minutely), window('2026-06-01T00:00:00Z', '2027-06-01T00:00:00Z'));
  assert.ok(out.length > 0 && out.length <= 2000);
  assert.equal(warn.mock.callCount(), 1);
  assert.match(warn.mock.calls[0].arguments[0], /Every five minutes/);
});
