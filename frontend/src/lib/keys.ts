/** True when a key press belongs to a text field (so app shortcuts must stay out of the way).
 *  Sliders, checkboxes, buttons and file pickers keep focus after use but don't take typing. */
export function isTyping(target: EventTarget | null, e?: { metaKey: boolean; ctrlKey: boolean }): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  if (el.tagName === "SELECT") return !(e && (e.metaKey || e.ctrlKey)); // ⌘-shortcuts still work from a dropdown
  if (el.isContentEditable || el.tagName === "TEXTAREA") return true;
  if (el.tagName === "INPUT") return !["range", "checkbox", "radio", "button", "file", "submit", "color"].includes((el as HTMLInputElement).type);
  return false;
}
