/**
 * Message-surface skins shared by every transcript in the app.
 *
 * The chat (Runtime) pane and the Work pane render different content — LLM
 * turns vs. verified zero-LLM envelopes — but a prompt bubble and an answer
 * body must look IDENTICAL in both. These constants are the single definition
 * of that look, so the two panes cannot drift apart the way they did when each
 * kept its own ad-hoc Tailwind soup.
 *
 * CSS hooks here are load-bearing: `composer-human-message` / `standalone-glass`
 * are styled from styles.css, not only by the utilities below.
 */

/**
 * Shared "user bubble" base — the rounded glass card a human turn is read as.
 * Also used by the inline edit composer, which must be pixel-identical to the
 * read-only bubble so clicking to edit can't reflow the turn.
 *
 * no-drag: sticky bubbles park at --sticky-human-top (~4px), sliding under the
 * titlebar's [-webkit-app-region:drag] strips (app-shell.tsx). Electron
 * resolves drag regions at the compositor level — z-index and pointer-events
 * don't help — so without the carve-out, clicking a stuck bubble drags the
 * window instead of opening the edit composer.
 */
export const USER_BUBBLE_BASE_CLASS =
  'composer-human-message standalone-glass relative flex w-full min-w-0 max-w-full flex-col gap-1.5 overflow-y-auto rounded-xl border bg-(--dt-user-bubble) px-3 py-2 text-left [-webkit-app-region:no-drag]'

/**
 * Assistant answer body — the text metrics every non-user turn is measured in.
 * Font size / indent / line height also arrive through
 * `[data-slot='aui_assistant-message-content']` in styles.css; this carries the
 * wrapping and text-preference utilities that sit above them.
 */
export const ASSISTANT_BODY_CLASS =
  'wrap-anywhere min-w-0 max-w-full overflow-hidden text-pretty text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground'
