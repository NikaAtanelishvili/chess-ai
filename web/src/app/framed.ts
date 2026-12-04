/**
 * Marks the page when it runs inside a frame (the Space page on huggingface.co), so the
 * stylesheet can leave room for the host's floating header. Data only: CSS draws it.
 */
export function markFramed(win: Pick<Window, "self" | "top"> = window, root: HTMLElement = document.documentElement) {
  let framed: boolean;
  try {
    framed = win.self !== win.top;
  } catch {
    framed = true; // a cross-origin parent can refuse even the comparison
  }
  if (framed) root.dataset.framed = "true";
  return framed;
}
