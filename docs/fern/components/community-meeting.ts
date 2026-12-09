/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The weekly community meeting, as the Community page's meeting card shows it.
 *
 * The calendar grids and agenda lists do not read this. They show what the
 * public Google Calendar holds, recurring meetings included, so a moved or
 * cancelled meeting changes there on the next refresh. When the meeting
 * moves, update the card here.
 */

const WEEKDAYS = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
] as const;

export const COMMUNITY_MEETING = {
  /** Day of the week, 0 = Sunday. */
  weekday: 2,
  /** Start time in Pacific, 24-hour. */
  hour: 9,
  minute: 0,
  joinUrl: "https://meet.google.com/zyn-hfqk-asm",
  notesUrl:
    "https://docs.google.com/document/d/1uR8xD_hlYGwV6QspvSc36k1H-wo1BUcVmFbHH9xlXd8/view",
} as const;

/** The meeting's schedule as the cadence card shows it: "Tuesday", "9:00", "AM". */
export const MEETING_SCHEDULE = {
  weekday: WEEKDAYS[COMMUNITY_MEETING.weekday],
  time: `${COMMUNITY_MEETING.hour % 12 || 12}:${String(COMMUNITY_MEETING.minute).padStart(2, "0")}`,
  meridiem: COMMUNITY_MEETING.hour < 12 ? "AM" : "PM",
};
