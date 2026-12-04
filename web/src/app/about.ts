/** The About page: the app's styles and theme. */
import "./styles/tokens.css";
import "./styles/app.css";
import { markFramed } from "./framed.ts";
import licensesUrl from "./licenses.txt?url";

markFramed();

// The theme: the saved choice, or the system's (and its changes) when there is none.
const saved = (() => {
  try {
    return window.localStorage.getItem("chessnet.theme");
  } catch {
    return null;
  }
})();
const systemDark = matchMedia("(prefers-color-scheme: dark)");
const applyTheme = () => {
  document.documentElement.dataset.theme =
    saved === "light" || saved === "dark" ? saved : systemDark.matches ? "dark" : "light";
};
applyTheme();
systemDark.addEventListener("change", applyTheme);

(document.getElementById("licenses") as HTMLAnchorElement).href = licensesUrl;
