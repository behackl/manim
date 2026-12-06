// Timeline entries describe scene time; packet indices only describe decoding.
export function packetAt(spans, logicalFrame) {
  let lo = 0, hi = spans.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (spans[mid][0] <= logicalFrame) lo = mid + 1;
    else hi = mid;
  }
  // A skipped interval holds the previous frame. Before the first output,
  // show the first available frame, and show nothing when there is no output.
  return spans[Math.max(0, lo - 1)]?.[2] ?? -1;
}

export function seekPlan(shown, target, every) {
  const checkpoint = every > 0 ? Math.floor(target / every) * every : 0;
  const reset = shown < checkpoint || shown > target;
  return { reset, first: reset ? checkpoint : shown + 1 };
}

function tickInterval(duration) {
  const approx = duration / 6;
  const base = 10 ** Math.floor(Math.log10(approx));
  return ([1, 2, 5, 10].find((factor) => factor * base >= approx) ?? 10) * base;
}

export function paintTimeline({ ruler, blocks, sections, timeline }) {
  ruler.replaceChildren();
  blocks.replaceChildren();
  sections.replaceChildren();
  if (timeline.duration <= 0) return;
  const relative = (seconds) => 100 * Math.max(0, Math.min(1, seconds / timeline.duration));
  const step = tickInterval(timeline.duration);
  for (let i = 0; i * step <= timeline.duration; i++) {
    const t = i * step;
    const label = document.createElement("span");
    label.className = "ruler-tick";
    label.style.left = `${relative(t)}%`;
    if (relative(t) > 85) label.style.transform = "translateX(-100%)";
    label.textContent = `${+t.toPrecision(4)}s`;
    ruler.append(label);
  }
  for (const entry of timeline.entries) {
    const item = document.createElement("span");
    item.style.left = `${relative(entry.start)}%`;
    if (entry.kind === "section") {
      item.className = "section-mark";
      item.title = entry.name;
      sections.append(item);
    } else if (entry.kind === "play" || entry.kind === "wait") {
      item.className = `segment ${entry.kind}${entry.skipped ? " skipped" : ""}`;
      item.style.width = `${Math.max(0, relative(entry.end) - relative(entry.start))}%`;
      const names = entry.animations.map(({type}) => type.split(".").at(-1)).join(" + ");
      const label = entry.kind === "wait" ? "Wait" : names || "Play";
      item.textContent = label;
      item.title = `${label} · ${entry.start.toFixed(2)}–${entry.end.toFixed(2)} s${entry.skipped ? " · skipped" : ""}`;
      blocks.append(item);
    }
  }
}
