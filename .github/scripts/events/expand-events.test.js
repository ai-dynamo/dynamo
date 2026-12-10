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

test('instants do not depend on the timezone of the host', () => {
  // The same series evaluated in three host zones must give identical instants.
  const script = `
    const ical = require('node-ical');
    const { expandEvents } = require('./expand-events');
    const ics = ${JSON.stringify(
      ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//t//EN', biweekly(['EXDATE;TZID=America/Los_Angeles:20261126T170000']), 'END:VCALENDAR'].join('\r\n'),
    )};
    const out = expandEvents(ical.sync.parseICS(ics), { from: new Date('2026-11-01T00:00:00Z'), to: new Date('2027-02-01T00:00:00Z') });
    process.stdout.write(JSON.stringify(out.map((e) => e.start.toISOString())));
  `;
  const results = ['America/Los_Angeles', 'UTC', 'Asia/Tokyo', 'Pacific/Auckland'].map((TZ) => {
    const r = spawnSync(process.execPath, ['-e', script], { cwd: __dirname, env: { ...process.env, TZ }, encoding: 'utf8' });
    assert.equal(r.status, 0, r.stderr);
    return r.stdout;
  });
  assert.equal(new Set(results).size, 1, `host timezones disagree:\n${results.join('\n')}`);
  assert.deepEqual(JSON.parse(results[0]).slice(0, 2), ['2026-11-13T01:00:00.000Z', '2026-12-11T01:00:00.000Z']);
});
