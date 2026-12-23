"""CSS for the session, recording, and index pages."""

from __future__ import annotations




_STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Microsoft JhengHei", system-ui, sans-serif;
  margin: 0; padding: 2rem; line-height: 1.5;
  background: #f5f6f8; color: #1f2328;
}
h1 { font-size: 1.6rem; margin: 0 0 .25rem; }
.intro { color: #57606a; margin: 0 0 1.5rem; }
.nav {
  display: flex; flex-wrap: wrap; align-items: center; gap: .75rem;
  margin: 0 0 1rem;
}
.nav a { color: #0969da; text-decoration: none; font-weight: 600; }
.nav a:hover { text-decoration: underline; }
.nav-actions {
  display: inline-flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin-left: auto;
}
.rebuild-page {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .25rem .65rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a;
}
.rebuild-page:hover:not(:disabled) { background: #ddf4ff; color: #0969da; border-color: #54aeff; }
.rebuild-page:disabled { opacity: .45; cursor: wait; }
.delete-page {
  appearance: none; border: 1px solid #ff8182; background: #ffebe9;
  cursor: pointer; border-radius: 6px; padding: .25rem .65rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #cf222e;
}
.delete-page:hover:not(:disabled) { background: #ffd7d5; }
.delete-page:disabled { opacity: .45; cursor: wait; }
.instruction-group {
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  padding: 0; margin: 0 0 1.25rem;
  box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.instruction-group > summary {
  display: flex; align-items: flex-start; gap: .75rem;
  cursor: pointer; user-select: none; list-style: none;
  padding: 1rem 1.5rem; font-size: 1.05rem; font-weight: 600;
}
.instruction-group > summary::-webkit-details-marker { display: none; }
.instruction-group > summary::before {
  content: "▶"; flex: 0 0 auto; font-size: .7rem; color: #57606a;
  transition: transform .15s ease; margin-top: .35rem;
}
.instruction-group[open] > summary::before { transform: rotate(90deg); }
.instruction-group > summary .instruction-summary-main {
  flex: 1 1 auto; min-width: 0;
  display: flex; flex-direction: column; gap: .4rem;
}
.instruction-group > summary .instruction-summary-top {
  display: flex; flex-wrap: wrap; align-items: center; gap: .45rem .55rem;
}
.instruction-group > summary .instruction-summary-line {
  display: flex; align-items: flex-start; gap: .45rem; min-width: 0;
}
.instruction-group > summary .instruction-number {
  flex: 0 0 auto; color: #57606a; font-variant-numeric: tabular-nums;
  line-height: 1.4;
}
.instruction-group > summary .instruction-title {
  flex: 1 1 auto; min-width: 0; line-height: 1.4; word-break: break-word;
}
.instruction-group > summary .instruction-summary-text {
  display: flex; flex-direction: column; gap: .2rem; min-width: 0;
}
.instruction-group > summary .instruction-expected {
  font-size: .82rem; font-weight: 500; color: #57606a; line-height: 1.35;
}
.instruction-group > summary .instruction-yolo-twin {
  font-size: .82rem; font-weight: 500; color: #57606a; line-height: 1.35;
}
.instruction-group > summary .instruction-verify-miss {
  font-size: .82rem; font-weight: 700; color: #cf222e; line-height: 1.35;
}
.instruction-group > summary .instruction-expected-empty {
  color: #8c959f; font-style: italic;
}
.instruction-group > summary .instruction-badges {
  display: inline-flex; flex-wrap: wrap; gap: .35rem; align-items: center;
}
.instruction-group > summary .step-time {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
}
.instruction-group > summary .instruction-summary-actions {
  display: inline-flex; flex-wrap: wrap; gap: .35rem; align-items: center;
  margin-left: auto;
}
.instruction-group[open] > summary { border-bottom: 1px solid #d0d7de; }
.copy-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.copy-instruction:hover { background: #eaeef2; color: #1f2328; }
.copy-instruction.copied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.delete-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.delete-instruction:hover { background: #ffebe9; color: #cf222e; border-color: #ff8182; }
.delete-instruction:disabled { opacity: .45; cursor: not-allowed; }
.add-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.add-instruction:hover { background: #ddf4ff; color: #0969da; border-color: #54aeff; }
.add-wait-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.add-wait-instruction:hover { background: #fff8c5; color: #9a6700; border-color: #d4a72c; }
.add-wait-instruction:disabled { opacity: .45; cursor: not-allowed; }
.collapse-row {
  display: flex; justify-content: center; align-items: center;
  padding: 0 1.5rem .85rem;
}
.collapse-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .25rem .7rem;
  font-size: .7rem; line-height: 1; font-family: inherit;
  color: #57606a; flex: 0 0 auto;
}
.collapse-instruction:hover { background: #eaeef2; color: #1f2328; }
.recording-toolbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin: 0 0 1.25rem;
}
.recording-toolbar .select-all-steps-label {
  display: inline-flex; align-items: center; gap: .4rem;
  font-size: .85rem; font-weight: 600; color: #57606a; cursor: pointer;
  user-select: none; margin-right: .15rem;
}
.recording-toolbar .select-all-steps-label input { margin: 0; }
.recording-toolbar .bulk-step-count {
  color: #57606a; font-size: .85rem; min-width: 5rem;
}
.bulk-delete-steps {
  appearance: none; border: 1px solid #ff8182; background: #ffebe9;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #cf222e;
}
.bulk-delete-steps:hover:not(:disabled) { background: #ffd7d5; }
.bulk-delete-steps:disabled { opacity: .45; cursor: not-allowed; }
.instruction-group.selected {
  border-color: #0969da;
  box-shadow: 0 0 0 1px #0969da, 0 1px 2px rgba(0,0,0,.04);
}
.instruction-group > summary .select-step {
  flex: 0 0 auto; margin: 0; cursor: pointer;
}
.instruction-group > summary .verify-step {
  flex: 0 0 auto; display: inline-flex; align-items: center; gap: .3rem;
  margin: 0; font-size: .75rem; font-weight: 600; color: #57606a;
  cursor: pointer; user-select: none; white-space: nowrap;
}
.instruction-group > summary .verify-step input {
  margin: 0; cursor: pointer;
}
.instruction-group > summary .verify-step:hover { color: #1f2328; }
@media (max-width: 720px) {
  .instruction-group > summary .instruction-summary-actions {
    margin-left: 0; width: 100%;
  }
}
.copy-all-instructions {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a;
}
.copy-all-instructions:hover:not(:disabled) { background: #eaeef2; color: #1f2328; }
.copy-all-instructions:disabled { opacity: .45; cursor: not-allowed; }
.copy-all-instructions.copied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.rename-recording {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a;
}
.rename-recording:hover:not(:disabled) { background: #eaeef2; color: #1f2328; }
.add-recording-step {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.add-recording-step:hover { background: #b6e3ff; }
.landmarks {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.landmarks.is-dirty {
  border-color: #0969da; background: #f0f7ff;
}
.landmarks-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.landmarks-groups {
  display: flex; flex-wrap: wrap; align-items: flex-start;
  gap: .85rem 1.25rem; margin: 0 0 .65rem;
}
.landmarks-group {
  margin: 0; flex: 1 1 14rem; min-width: 12rem; max-width: 100%;
}
.landmarks-group-label {
  margin: 0 0 .35rem; font-size: .8rem; font-weight: 600; color: #8c959f;
}
.landmarks-side-groups {
  display: flex; flex-direction: column; gap: .35rem;
}
.landmarks-side-group {
  margin: 0; border: 1px solid #d8dee4; border-radius: 6px; background: #fff;
}
.landmarks-side-group > summary {
  display: flex; align-items: center; gap: .35rem;
  cursor: pointer; user-select: none; list-style: none;
  margin: 0; padding: .3rem .45rem;
  font-size: .75rem; font-weight: 700; color: #57606a;
}
.landmarks-side-group > summary::-webkit-details-marker { display: none; }
.landmarks-side-group > summary::before {
  content: "▶"; flex: 0 0 auto; font-size: .65rem; color: #8c959f;
  transition: transform .15s ease;
}
.landmarks-side-group[open] > summary::before { transform: rotate(90deg); }
.landmarks-side-group > summary .landmarks-side-count {
  margin-left: auto; font-weight: 600; color: #8c959f;
}
.landmarks-side-group > summary .landmarks-side-count.has-selected {
  color: #0969da;
}
.landmarks-side-group .landmarks-list {
  padding: 0 .45rem .4rem;
}
.landmarks-list {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: .25rem;
}
.landmarks-list label {
  display: flex; align-items: flex-start; gap: .45rem;
  font-size: .85rem; font-weight: 500; cursor: pointer; color: #1f2328;
}
.landmarks-list input { margin-top: .2rem; flex: 0 0 auto; }
.apply-landmarks {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.apply-landmarks:hover:not(:disabled) { background: #b6e3ff; }
.apply-landmarks:disabled { opacity: .45; cursor: not-allowed; }
.apply-landmarks.dirty:not(:disabled) {
  box-shadow: 0 0 0 2px rgba(9, 105, 218, 0.28);
}
.apply-landmarks.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.landmarks-status {
  display: inline-block; margin-left: .5rem;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.landmarks-status.pending { color: #0969da; }
.landmarks-status.error { color: #cf222e; }
.vision-retry {
  margin: 0 1.5rem 1rem; padding: .75rem .9rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.vision-retry.failed { border-color: #eac54f; background: #fff8c5; }
.vision-retry-title { font-weight: 600; margin: 0 0 .35rem; }
.vision-retry-note { margin: 0 0 .6rem; color: #57606a; font-size: .85rem; }
.rerun-yolo-ocr {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.rerun-yolo-ocr:hover:not(:disabled) { background: #b6e3ff; }
.rerun-yolo-ocr:disabled { opacity: .45; cursor: not-allowed; }
.vision-retry-status {
  margin-left: .6rem; font-size: .8rem; font-weight: 600; color: #57606a;
}
.vision-retry-status.error { color: #cf222e; }
.pick-target {
  margin: 0 1.5rem 1rem; padding: .75rem .9rem;
  border: 1px solid #0969da; border-radius: 8px; background: #ddf4ff;
}
.pick-target-title { font-weight: 600; margin: 0 0 .35rem; }
.pick-target-note { margin: 0 0 .6rem; color: #57606a; font-size: .85rem; }
.pick-target-filter {
  display: block; width: 100%; max-width: 28rem; box-sizing: border-box;
  margin: 0 0 .6rem; padding: .35rem .55rem;
  border: 1px solid #d0d7de; border-radius: 6px; font: inherit;
}
.pick-target-list {
  list-style: none; margin: 0 0 .65rem; padding: 0;
  max-height: 16rem; overflow: auto;
  border: 1px solid #d0d7de; border-radius: 6px; background: #fff;
}
.pick-target-list li { margin: 0; padding: 0; border-bottom: 1px solid #eaeef2; }
.pick-target-list li:last-child { border-bottom: 0; }
.pick-target-list label {
  display: flex; gap: .5rem; align-items: flex-start;
  padding: .4rem .55rem; cursor: pointer; font-size: .85rem;
}
.pick-target-list label:hover { background: #f6f8fa; }
.pick-target-list input { margin-top: .2rem; flex: 0 0 auto; }
.pick-target-list li[hidden] { display: none; }
.apply-pick-target {
  appearance: none; border: 1px solid #0969da; background: #fff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.apply-pick-target:hover:not(:disabled) { background: #b6e3ff; }
.apply-pick-target:disabled { opacity: .45; cursor: not-allowed; }
.pick-target-status {
  margin-left: .6rem; font-size: .8rem; font-weight: 600; color: #57606a;
}
.pick-target-status.error { color: #cf222e; }
.typed-text {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.typed-text-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.typed-text-choices {
  display: flex; flex-wrap: wrap; gap: .5rem; margin: 0 0 .5rem;
}
.typed-text-choice {
  appearance: none; border: 1px solid #d0d7de; background: #fff;
  cursor: pointer; border-radius: 6px; padding: .25rem .55rem;
  font-size: .8rem; line-height: 1.3; font-family: inherit; color: #1f2328;
}
.typed-text-choice:hover { border-color: #0969da; background: #f6f8fa; }
.typed-text-choice.selected {
  border-color: #0969da; background: #ddf4ff; font-weight: 600; color: #0969da;
}
.typed-text-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.typed-text-input {
  flex: 1 1 16rem; min-width: 12rem;
  font-family: inherit; font-size: .9rem; line-height: 1.3;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.apply-typed-text {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-typed-text:hover:not(:disabled) { background: #b6e3ff; }
.apply-typed-text:disabled { opacity: .45; cursor: not-allowed; }
.apply-typed-text.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.typed-text-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.typed-text-status.error { color: #cf222e; }
.instruction-edit-panels {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem; padding: 0 1.5rem; margin: 0 0 1rem;
}
.expected-outcome {
  margin: 0; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.expected-outcome-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.expected-outcome-row {
  display: flex; flex-wrap: wrap; align-items: flex-start; gap: .5rem;
}
.expected-outcome-row label {
  display: inline-flex; align-items: center; gap: .35rem;
  font-size: .85rem; color: #1f2328; font-weight: 600;
}
.expected-outcome-input {
  flex: 1 1 16rem; min-width: 12rem; min-height: 2.6rem; resize: vertical;
  font-family: inherit; font-size: .9rem; line-height: 1.3;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.apply-expected-outcome {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-expected-outcome:hover:not(:disabled) { background: #b6e3ff; }
.apply-expected-outcome:disabled { opacity: .45; cursor: not-allowed; }
.apply-expected-outcome.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.expected-outcome-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.expected-outcome-status.error { color: #cf222e; }
.verify-conditions {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.verify-conditions-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.verify-conditions-status {
  font-size: .75rem; font-weight: 600; color: #57606a;
}
.verify-conditions-status.error { color: #cf222e; }
.verify-conditions-list {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: .35rem;
}
.verify-condition-row label {
  display: grid; grid-template-columns: auto 8.5rem minmax(0, 1fr);
  gap: .35rem .75rem; align-items: start; cursor: pointer; margin: 0;
}
.verify-condition-row input { margin: .15rem 0 0; cursor: pointer; }
.verify-condition-label {
  color: #57606a; font-size: .8rem; font-weight: 600;
}
.verify-condition-value {
  color: #1f2328; font-size: .9rem; word-break: break-word;
}
.verify-condition-value .mono { font-size: .85rem; }
.verify-condition-row.is-off .verify-condition-value { color: #8c959f; }
.verify-condition-row.is-mismatch {
  margin: 0 -.35rem; padding: .2rem .35rem; border-radius: 6px;
  background: #ffebe9; outline: 1px solid #ff8182;
}
.verify-condition-row.is-mismatch .verify-condition-label,
.verify-condition-row.is-mismatch .verify-condition-value { color: #cf222e; }
.verify-conditions.is-readonly .verify-condition-row.is-mismatch input { accent-color: #cf222e; }
.verify-conditions.is-readonly .verify-condition-row label,
.verify-conditions.is-readonly .verify-condition-row input { cursor: default; }
.verify-conditions-empty {
  margin: 0; color: #57606a; font-size: .9rem;
}
.cached-tool-calls {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.cached-tool-calls-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.cached-tool-calls-list {
  list-style: none; margin: 0; padding: 0;
}
.cached-tool-call {
  margin: 0 0 .75rem; padding: .6rem .75rem;
  border: 1px solid #d0d7de; border-radius: 6px; background: #fff;
}
.cached-tool-call:last-child { margin-bottom: 0; }
.cached-tool-call-title {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin: 0 0 .4rem;
}
.cached-tool-call-name {
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
  font-size: .9rem; font-weight: 700; color: #1f2328;
}
.cached-tool-call .meta { margin: 0 0 .5rem; }
.cached-tool-call .meta dl {
  display: grid; grid-template-columns: 8.5rem minmax(0, 1fr);
  gap: .35rem .75rem; margin: 0;
}
.cached-tool-call .meta dt {
  margin: 0; color: #57606a; font-size: .8rem; font-weight: 600;
}
.cached-tool-call .meta dd {
  margin: 0; color: #1f2328; font-size: .9rem; word-break: break-word;
}
.cached-tool-call .args { margin: 0; }
.cached-tool-calls-empty {
  margin: 0; color: #57606a; font-size: .9rem;
}
.step-instruction {
  margin: 0; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.step-instruction-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.step-instruction-row {
  display: flex; flex-wrap: wrap; align-items: flex-start; gap: .5rem;
}
.step-instruction-input {
  flex: 1 1 16rem; min-width: 12rem; min-height: 2.6rem; resize: vertical;
  font-family: inherit; font-size: .9rem; line-height: 1.3;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.apply-step-instruction {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-step-instruction:hover:not(:disabled) { background: #b6e3ff; }
.apply-step-instruction:disabled { opacity: .45; cursor: not-allowed; }
.apply-step-instruction.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.step-instruction-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.step-instruction-status.error { color: #cf222e; }
.char-target {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.char-target-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.char-target-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.char-target-row label {
  display: flex; align-items: flex-start; gap: .45rem;
  font-size: .85rem; font-weight: 500; cursor: pointer; color: #1f2328;
  flex: 1 1 16rem;
}
.char-target-row input { margin-top: .2rem; flex: 0 0 auto; }
.apply-char-target {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-char-target:hover:not(:disabled) { background: #b6e3ff; }
.apply-char-target:disabled { opacity: .45; cursor: not-allowed; }
.apply-char-target.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.char-target-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.char-target-status.error { color: #cf222e; }
.add-step-dialog-backdrop {
  display: none; position: fixed; inset: 0; z-index: 40;
  align-items: center; justify-content: center;
  background: rgba(31,35,40,.45); padding: 1.25rem;
}
.add-step-dialog-backdrop.open { display: flex; }
.add-step-dialog {
  width: min(34rem, 100%); max-height: 90vh; overflow: auto;
  background: #fff; color: #1f2328; border-radius: 10px;
  border: 1px solid #d0d7de; box-shadow: 0 8px 24px rgba(0,0,0,.12);
  padding: 1.15rem 1.35rem 1.25rem;
}
.add-step-dialog h2 {
  margin: 0 0 .85rem; font-size: 1.1rem;
}
.add-step-field { margin: 0 0 .75rem; }
.add-step-field label {
  display: block; margin: 0 0 .3rem;
  font-size: .8rem; font-weight: 700; color: #57606a;
}
.add-step-field input,
.add-step-field select,
.add-step-field textarea {
  width: 100%; font-family: inherit; font-size: .9rem;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.add-step-field textarea { min-height: 4.2rem; resize: vertical; }
.add-step-actions {
  display: flex; justify-content: flex-end; gap: .5rem; margin-top: 1rem;
}
.add-step-actions button {
  appearance: none; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit; font-weight: 600;
  cursor: pointer;
}
.add-step-cancel {
  border: 1px solid #d0d7de; background: #f6f8fa; color: #57606a;
}
.add-step-cancel:hover { background: #eaeef2; color: #1f2328; }
.add-step-submit {
  border: 1px solid #0969da; background: #ddf4ff; color: #0969da;
}
.add-step-submit:hover:not(:disabled) { background: #b6e3ff; }
.add-step-submit:disabled { opacity: .45; cursor: not-allowed; }
.add-step-status {
  margin: .25rem 0 0; font-size: .8rem; font-weight: 600; color: #57606a;
}
.add-step-status.error { color: #cf222e; }
.hand-ops {
  list-style: disc; margin: 0; padding: 1rem 1.5rem 1.25rem 2.5rem;
}
.hand-op { margin: 0 0 1.25rem; }
.hand-op:last-child { margin-bottom: 0; }
.hand-op-title {
  display: flex; align-items: center; gap: .5rem; flex-wrap: wrap;
  font-weight: 600; margin: 0 0 .75rem;
}
.hand-op-action {
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.smart-cycle-meta { padding: 1rem 1.5rem 0; }
.session-verify {
  margin: 1rem 1.5rem 0; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.session-verify-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.session-verify .meta { margin: 0; }
.session-verify .shots { margin-top: .75rem; }
.executed-tools { border-top: 1px solid #d0d7de; }
.executed-tools h3 { font-size: 1rem; margin: 0; padding: 1rem 1.5rem 0; }
.meta { margin: 0 0 1rem; }
.meta dl { display: grid; grid-template-columns: max-content 1fr; gap: .25rem 1rem; margin: 0; }
.meta dt { color: #57606a; font-weight: 600; }
.meta dd { margin: 0; word-break: break-word; white-space: pre-wrap; }
.badge { display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.badge.ok { background: #dafbe1; color: #116329; }
.badge.fail { background: #ffebe9; color: #cf222e; }
.badge.neutral { background: #eaeef2; color: #57606a; }
.args { margin: 0 0 1rem; border: 1px solid #d0d7de; border-radius: 6px; background: #f6f8fa; }
.args > summary { cursor: pointer; padding: .5rem .8rem; font-weight: 600; color: #57606a; user-select: none; }
.args[open] > summary { border-bottom: 1px solid #d0d7de; }
.args-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
.args-table th, .args-table td { text-align: left; vertical-align: top; padding: .35rem .8rem; border-top: 1px solid #eaeef2; }
.args-table tr:first-child th, .args-table tr:first-child td { border-top: none; }
.args-table th { width: 30%; color: #57606a; font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-weight: 600; word-break: break-word; }
.args-table td { font-family: ui-monospace, "Cascadia Code", Consolas, monospace; word-break: break-word; white-space: pre-wrap; }
.args-empty { margin: 0; padding: .5rem .8rem; color: #8c959f; }
.shots { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem; }
.shot { min-width: 0; }
.shot .label { font-weight: 600; color: #57606a; margin: 0 0 .4rem; font-size: .9rem; }
.shot a { display: block; }
.shot img { width: 100%; height: auto; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; }
.shot .missing { color: #8c959f; font-style: italic; }
.playback-frame img { width: 100%; height: auto; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; }
.playback-caption { margin: .75rem 0; font-weight: 600; }
.playback-controls { display: flex; flex-wrap: wrap; gap: .5rem; }
.playback-controls button {
  appearance: none; border: 1px solid #d0d7de; background: #fff;
  border-radius: 6px; padding: .4rem .8rem; font: inherit; font-weight: 600;
  color: #1f2328; cursor: pointer;
}
.playback-controls button:hover { background: #eaeef2; }
.playback-controls button:disabled { color: #8c959f; cursor: default; background: #fff; }
.tabs {
  display: flex; flex-wrap: wrap; gap: .35rem; margin: 0 0 1.25rem;
  border-bottom: 1px solid #d0d7de; padding-bottom: .35rem;
}
.tabs button {
  appearance: none; border: 1px solid transparent; background: transparent;
  cursor: pointer; border-radius: 6px 6px 0 0; padding: .45rem .9rem;
  font-size: .95rem; font-family: inherit; color: #57606a; font-weight: 600;
}
.tabs button:hover { color: #1f2328; background: #eaeef2; }
.tabs button.active {
  color: #0969da; border-color: #d0d7de #d0d7de #f5f6f8; background: #fff;
  margin-bottom: -1px; border-bottom-color: #fff;
}
.tab-panel[hidden] { display: none; }
.time-profile { margin: 0 0 1.5rem; }
.time-profile-note {
  margin: 0 0 1rem; padding: .65rem .9rem; border-radius: 8px;
  border: 1px solid #d0d7de; background: #f6f8fa; color: #57606a; font-size: .9rem;
}
.time-profile-summary {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
  gap: .75rem; margin: 0 0 1.25rem;
}
.time-profile-card {
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  padding: .85rem 1rem; box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.time-profile-card .label {
  margin: 0 0 .25rem; color: #57606a; font-size: .8rem; font-weight: 600;
}
.time-profile-card .value {
  margin: 0; font-size: 1.25rem; font-weight: 700; font-variant-numeric: tabular-nums;
}
.time-profile h2 {
  font-size: 1.1rem; margin: 0 0 .65rem;
}
.time-profile-table {
  width: 100%; border-collapse: collapse; background: #fff;
  border: 1px solid #d0d7de; border-radius: 10px; overflow: hidden;
  box-shadow: 0 1px 2px rgba(0,0,0,.04); margin: 0 0 1.25rem;
}
.time-profile-table th, .time-profile-table td {
  text-align: left; vertical-align: top; padding: .65rem .9rem;
  border-top: 1px solid #d0d7de; font-size: .9rem;
}
.time-profile-table thead th {
  border-top: none; background: #f6f8fa; color: #57606a; font-size: .8rem;
}
.time-profile-table td.num, .time-profile-table th.num {
  text-align: right; font-variant-numeric: tabular-nums;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.time-profile-bar {
  display: block; height: .55rem; border-radius: 999px; background: #eaeef2;
  overflow: hidden; min-width: 4.5rem;
}
.time-profile-bar > span {
  display: block; height: 100%; background: #0969da; border-radius: 999px;
}
.time-profile-step {
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  margin: 0 0 .75rem; box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.time-profile-step > summary {
  cursor: pointer; user-select: none; list-style: none;
  padding: .75rem 1rem; font-weight: 600; display: flex;
  align-items: center; justify-content: space-between; gap: .75rem; flex-wrap: wrap;
}
.time-profile-step > summary::-webkit-details-marker { display: none; }
.time-profile-step .step-meta {
  color: #57606a; font-weight: 500; font-size: .85rem;
  font-variant-numeric: tabular-nums;
}
.time-profile-step .phase-table { margin: 0; border: none; border-radius: 0; box-shadow: none; }
.time-profile-detail td { color: #656d76; font-size: 0.92em; }
.time-profile-detail .roi-meta {
  display: block; margin-top: .15rem; color: #8c959f;
  font-weight: 500; font-variant-numeric: tabular-nums; font-size: 0.92em;
}
.time-profile-gap {
  display: flex; align-items: center; justify-content: space-between; gap: .75rem;
  flex-wrap: wrap; margin: -.35rem 0 .75rem; padding: .45rem .9rem;
  border: 1px dashed #d0d7de; border-radius: 8px; background: #f6f8fa;
  color: #57606a; font-size: .85rem; font-weight: 600;
}
.time-profile-gap .gap-meta {
  font-weight: 500; font-variant-numeric: tabular-nums;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.time-profile .empty { color: #8c959f; font-style: italic; }
@media (max-width: 720px) { .shots { grid-template-columns: 1fr; } }
""".strip()


_INDEX_STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Microsoft JhengHei", system-ui, sans-serif;
  margin: 0; padding: 2rem; line-height: 1.5;
  background: #f5f6f8; color: #1f2328;
}
h1 { font-size: 1.6rem; margin: 0 0 .25rem; }
.intro { color: #57606a; margin: 0 0 .75rem; }
.bulk-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem .75rem;
  margin: 0 0 1.25rem; padding: .65rem .9rem;
  background: #fff; border: 1px solid #d0d7de; border-radius: 8px;
}
.bulk-bar .bulk-count { color: #57606a; font-size: .9rem; min-width: 5.5rem; }
.bulk-bar button {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .35rem .7rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
}
.bulk-bar button:hover:not(:disabled) { background: #eaeef2; }
.bulk-bar button:disabled { opacity: .45; cursor: not-allowed; }
.bulk-bar .bulk-bug { color: #9a6700; border-color: #d4a72c; background: #fff8c5; }
.bulk-bar .bulk-bug:hover:not(:disabled) { background: #fff1a8; }
.bulk-bar .bulk-delete { color: #cf222e; border-color: #ff8182; background: #ffebe9; }
.bulk-bar .bulk-delete:hover:not(:disabled) { background: #ffd7d5; }
.empty { color: #8c959f; font-style: italic; }
.reports {
  width: 100%; border-collapse: collapse; background: #fff;
  border: 1px solid #d0d7de; border-radius: 10px; overflow: hidden;
  box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.reports th, .reports td {
  text-align: left; vertical-align: top; padding: .75rem 1rem;
  border-top: 1px solid #d0d7de;
}
.reports thead th {
  border-top: none; background: #f6f8fa; color: #57606a; font-size: .85rem;
}
.reports thead th.sortable {
  cursor: pointer; user-select: none; white-space: nowrap;
}
.reports thead th.sortable:hover { color: #1f2328; background: #eaeef2; }
.reports thead th.sortable::after {
  content: "⇅"; display: inline-block; margin-left: .35rem;
  font-size: .7rem; opacity: .35; vertical-align: middle;
}
.reports thead th.sortable[aria-sort="ascending"]::after { content: "▲"; opacity: .85; }
.reports thead th.sortable[aria-sort="descending"]::after { content: "▼"; opacity: .85; }
.reports thead th.no-sort { width: 5.5rem; text-align: center; }
.reports thead th.select-col,
.reports td.select-col {
  width: 2.5rem; text-align: center; vertical-align: middle; padding-left: .75rem; padding-right: .5rem;
}
.reports td.actions { text-align: center; vertical-align: middle; white-space: nowrap; }
.select-run, .select-all {
  appearance: none; -webkit-appearance: none;
  width: 1rem; height: 1rem; cursor: pointer;
  margin: 0; vertical-align: middle;
  border: 1.5px solid #c9d1d9; border-radius: 3px;
  background: #f6f8fa; box-shadow: inset 0 0 0 1px #fff;
}
.select-run:hover, .select-all:hover { border-color: #96c8ff; background: #eef5ff; }
.select-run:checked, .select-all:checked {
  border-color: #54aeff; background: #54aeff;
  box-shadow: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='none' stroke='%23ffffff' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round' d='M3.5 8.5l3 3 6-6'/%3E%3C/svg%3E");
  background-size: 100% 100%;
}
.select-run:indeterminate, .select-all:indeterminate {
  border-color: #54aeff; background: #54aeff;
  box-shadow: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='none' stroke='%23ffffff' stroke-width='2.2' stroke-linecap='round' d='M4 8h8'/%3E%3C/svg%3E");
  background-size: 100% 100%;
}
.select-run:disabled, .select-all:disabled { opacity: .45; cursor: wait; }
.delete-run, .bug-run {
  appearance: none; border: 1px solid transparent; background: transparent;
  cursor: pointer; border-radius: 6px;
  padding: .2rem .4rem; font-size: 1rem; line-height: 1;
}
.delete-run { color: #cf222e; }
.delete-run:hover { background: #ffebe9; border-color: #ff8182; }
.delete-run:disabled { opacity: .45; cursor: wait; }
.bug-run { color: #9a6700; }
.bug-run:hover { background: #fff8c5; border-color: #d4a72c; }
.bug-run:disabled { opacity: .45; cursor: wait; }
.reports tbody tr:hover { background: #f6f8fa; }
.reports tbody tr.selected { background: #ddf4ff; }
.reports tbody tr.selected:hover { background: #cceafc; }
.reports a { color: #0969da; text-decoration: none; font-weight: 600; word-break: break-all; }
.reports a:hover { text-decoration: underline; }
.badge { display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.badge.ok { background: #dafbe1; color: #116329; }
.badge.fail { background: #ffebe9; color: #cf222e; }
.badge.neutral { background: #eaeef2; color: #57606a; }
.mono { font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-size: .9rem; }
.tabs {
  display: flex; flex-wrap: wrap; gap: .35rem; margin: 0 0 1.25rem;
  border-bottom: 1px solid #d0d7de; padding-bottom: .35rem;
}
.tabs button {
  appearance: none; border: 1px solid transparent; background: transparent;
  cursor: pointer; border-radius: 6px 6px 0 0; padding: .45rem .9rem;
  font-size: .95rem; font-family: inherit; color: #57606a; font-weight: 600;
}
.tabs button:hover { color: #1f2328; background: #eaeef2; }
.tabs button.active {
  color: #0969da; border-color: #d0d7de #d0d7de #f5f6f8; background: #fff;
  margin-bottom: -1px; border-bottom-color: #fff;
}
.tab-panel[hidden] { display: none; }
@media (max-width: 720px) {
  .instruction-edit-panels { grid-template-columns: 1fr; }
  .reports, .reports thead, .reports tbody, .reports th, .reports td, .reports tr { display: block; }
  .reports thead { display: none; }
  .reports tr { border-top: 1px solid #d0d7de; padding: .5rem 0; }
  .reports td { border-top: none; padding: .25rem 1rem; }
  .reports td.select-col { padding-top: .5rem; }
  .reports td.select-col::before { display: none; }
  .reports td::before {
    content: attr(data-label); display: block; color: #57606a;
    font-size: .75rem; font-weight: 600; margin-bottom: .1rem;
  }
}
""".strip()
