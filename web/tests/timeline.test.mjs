import assert from "node:assert/strict";
import test from "node:test";

import {packetAt, seekPlan} from "../editor/timeline.mjs";

test("a frozen wait covers many frames without advancing the packet", () => {
  const spans = [[0, 1, 0], [1, 60, 1], [61, 1, 2]];
  assert.equal(packetAt(spans, 0), 0);
  assert.equal(packetAt(spans, 1), 1);
  assert.equal(packetAt(spans, 60), 1);
  assert.equal(packetAt(spans, 61), 2);
});

test("skipped spans hold the previous output and empty output has no target", () => {
  const spans = [[3, 1, 0], [10, 1, 2]];
  assert.equal(packetAt([], 9), -1);
  assert.equal(packetAt(spans, 0), 0);
  assert.equal(packetAt(spans, 9), 0);
  assert.equal(packetAt(spans, 10), 2);
  assert.equal(packetAt(spans, 25), 2);
});

test("a jump never replays older chunks", () => {
  assert.deepEqual(seekPlan(-1, 126, 60), {reset: true, first: 120});
  assert.deepEqual(seekPlan(126, 122, 60), {reset: true, first: 120});
  assert.deepEqual(seekPlan(122, 126, 60), {reset: false, first: 123});
  assert.deepEqual(seekPlan(59, 60, 60), {reset: true, first: 60});
  assert.deepEqual(seekPlan(126, 62, 0), {reset: true, first: 0});
});
