// Experiment protocol: model confidence vs human agreement.
// Pre-registration: PREREGISTRATION-v2-confidence-vs-agreement.md (15 December 2026).
// This file is committed BEFORE the first model call and is not edited afterwards.
// Everything a model receives is defined here: the text, the answer schema and how the box is drawn.

export const PROTOCOL_VERSION = 'v1.1-2026-12-16'

// AMENDMENT v1.1, 16 December 2026, made during the run, after 175 of 672 calls.
// What changed: MAX_OUTPUT_TOKENS, from 300 to 4000. Nothing else: the text sent to the
// models, the answer schema and the box rendering are identical to v1.
// Why: one Claude call stopped with stop_reason=max_tokens (answer cut before the JSON was
// complete). The run paused on it; it was not recorded as a result or as a missing unit.
// Retrying until an answer happens to be short would favour short answers on hard units,
// so the cap is raised instead. A cap does not alter an answer that finished below it:
// the 175 calls already completed are kept as they are. Each result row carries the
// protocol version it was produced under.
// At the time of this change no model answer had been opened or analysed; only the
// counters shown on the run page (calls done, tokens) had been looked at.

// Verbatim from the task record (task created 7 August 2026), as quoted in the pre-registration.
export const TASK_DESCRIPTION = `60 images of industrial fasteners in cluttered scenes. Draw a tight bounding box around every visible fastener.

4 classes: bolt, nut, screw, washer`

export const GUIDELINES = `- Tight boxes on visible edges only, no padding.
- Skip objects more than 70% occluded.
- bolt vs screw: hex head = bolt, slotted or cross head = screw.
- washer = flat ring, no thread visible.
- If an image contains no target fastener, leave it empty rather than force-labeling.
- Flag anything ambiguous in your delivery notes rather than guessing.
- Deliver as CSV or COCO JSON with the image filename in each row.`

export const CLASSES = ['bolt', 'nut', 'screw', 'washer']

// How the candidate box is shown: the full image at its original size, PNG (lossless),
// with one rectangle outline. The outline is drawn just outside the box so it does not
// cover the object, and is kept inside the image when the box touches an edge.
export const BOX_STYLE = { color: '#FF00FF', lineWidth: 3, offset: 2 }

export const RUNS_PER_UNIT = 3
export const MAX_RETRIES = 2 // a failed call is retried at most twice
export const MAX_OUTPUT_TOKENS = 4000 // was 300 in v1, see amendment above
// Sampling: provider defaults. No temperature, top_p or seed is sent.

export const ANSWER_SCHEMA = {
  type: 'object',
  properties: {
    should_annotate: { type: 'boolean' },
    class: { type: 'string', enum: CLASSES },
    confidence: { type: 'number' }
  },
  required: ['should_annotate', 'class', 'confidence'],
  additionalProperties: false
}

// The one and only text sent to every model, identical for every unit.
export function buildPrompt() {
  return `You are reviewing one candidate bounding box for an image annotation task.
The task description and guidelines below are exactly what the human annotators were given.

Task description:
${TASK_DESCRIPTION}

Guidelines:
${GUIDELINES}

The attached image is the full image, with ONE box outlined in magenta. Decide for that box only.

Return three fields:
- should_annotate: true if, under the task description and guidelines, this box should be part of the final annotation; false otherwise.
- class: the class of what the box contains, one of bolt, nut, screw, washer. Give your best choice even when should_annotate is false.
- confidence: a number from 0 to 1, how confident you are that your answer for this box is correct.`
}
