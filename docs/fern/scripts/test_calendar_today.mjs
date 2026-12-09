// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Checks the grid helpers in docs/fern/components/calendar-today.ts.
// Run (Node 22.18 or later): node --test docs/fern/scripts/test_calendar_today.mjs
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

// The components import each other without a file extension, as Fern expects.
registerHooks({
  resolve(specifier, context, next) {
    try {
      return next(specifier, context);
    } catch (err) {
      if (!specifier.startsWith(".")) throw err;
      return next(`${specifier}.ts`, context);
    }
  },
});

const { eventsInMonth, isBeforeToday } = await import("../components/calendar-today.ts");

test("dims only days before today", () => {
  const today = { year: 2026, month: 11, day: 8 }; // Dec 8, 2026
  assert.equal(isBeforeToday(today, 2026, 11, 7), true);
  assert.equal(isBeforeToday(today, 2026, 11, 8), false);
  assert.equal(isBeforeToday(today, 2026, 11, 9), false);
  assert.equal(isBeforeToday(today, 2026, 10, 30), true);
  assert.equal(isBeforeToday(today, 2027, 0, 1), false);
});

test("dims nothing when today is unknown", () => {
  assert.equal(isBeforeToday(null, 2000, 0, 1), false);
});

test("picks a month's events, soonest first", () => {
  const event = (start, month, year = "2026") => ({ start, month, year });
  // Upcoming events come soonest first and past ones latest first, as the grids join them.
  const upcoming = [event("2026-12-10T01:00:00.000Z", "Dec"), event("2027-01-08T01:00:00.000Z", "Jan", "2027")];
  const past = [event("2026-12-03T16:30:00.000Z", "Dec"), event("2026-12-01T16:00:00.000Z", "Dec"), event("2026-11-19T16:30:00.000Z", "Nov")];
  assert.deepEqual(
    eventsInMonth([...upcoming, ...past], 2026, 11).map((e) => e.start),
    ["2026-12-01T16:00:00.000Z", "2026-12-03T16:30:00.000Z", "2026-12-10T01:00:00.000Z"],
  );
  assert.deepEqual(eventsInMonth(past, 2025, 11), []);
});
